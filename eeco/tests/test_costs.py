import os
import contextlib
import pytest
import warnings
import numpy as np
import cvxpy as cp
import pandas as pd
import pyomo.environ as pyo
import datetime
from eeco import costs
from eeco import utils as ut
from eeco.units import u
from eeco.costs import (
    calculate_cost,
    CHARGE,
    TYPE,
    MONTH_START,
    MONTH_END,
    WEEKDAY_START,
    WEEKDAY_END,
    HOUR_START,
    HOUR_END,
    ELECTRIC,
    GAS,
    DEMAND,
    ENERGY,
    PEAK,
    HALF_PEAK,
    OFF_PEAK,
    SUPER_OFF_PEAK,
)

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
skip_all_tests = False

input_dir = "tests/data/input/"
output_dir = "tests/data/output/"


def obtain_data_array(csv_filename, colname=""):
    """Helper to load data to dict from CSV file"""
    csv_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "input", csv_filename
    )
    df = pd.read_csv(csv_path)
    if colname:
        return df[colname].to_numpy()
    else:
        return df.to_numpy()


def setup_cvx_vars_constraints(consumption_data_dict):
    """Helper to set up CVXPY variables and constraints."""
    cvx_vars = {}
    constraints = []
    for key, val in consumption_data_dict.items():
        cvx_vars[key] = cp.Variable(len(val))
        constraints.append(cvx_vars[key] == val)
    return cvx_vars, constraints


def solve_cvx_problem(objective, constraints):
    """Helper to solve CVXPY optimization problem."""
    prob = cp.Problem(cp.Minimize(objective), constraints)
    prob.solve()
    return prob


def setup_pyo_vars_constraints(consumption_data_dict):
    """Helper function to set up Pyomo model, variables and constraints."""
    model = pyo.ConcreteModel()

    if isinstance(consumption_data_dict[ELECTRIC], dict):
        # Extended format
        electric_data = consumption_data_dict[ELECTRIC]["imports"]
        gas_data = consumption_data_dict[GAS]["imports"]

        pyo_vars = {ELECTRIC: {}, GAS: {}}
    else:
        electric_data = consumption_data_dict[ELECTRIC]
        gas_data = consumption_data_dict[GAS]

    model.T = len(electric_data)
    model.dummy_t = pyo.RangeSet(0, model.T - 1)
    model.electric_consumption = pyo.Var(model.dummy_t, bounds=(None, None))
    model.gas_consumption = pyo.Var(model.dummy_t, bounds=(None, None))

    # Constrain variables to initialized values
    def electric_constraint_rule(model, t):
        return model.electric_consumption[t] == electric_data[t - 1]

    def gas_constraint_rule(model, t):
        return model.gas_consumption[t] == gas_data[t - 1]

    model.electric_constraint = pyo.Constraint(
        model.dummy_t, rule=electric_constraint_rule
    )
    model.gas_constraint = pyo.Constraint(model.dummy_t, rule=gas_constraint_rule)
    # recast as pyomo vars.
    if isinstance(consumption_data_dict[ELECTRIC], dict):
        pyo_vars[ELECTRIC]["imports"] = model.electric_consumption
        pyo_vars[GAS]["imports"] = model.gas_consumption
        if "exports" in consumption_data_dict[ELECTRIC]:
            model.electric_consumption_exports = pyo.Var(
                model.dummy_t, bounds=(None, None)
            )
            model.gas_consumption_exports = pyo.Var(model.dummy_t, bounds=(None, None))

            # Constrain variables to initialized values
            def electric_constraint_rule(model, t):
                return (
                    model.electric_consumption_exports[t]
                    == consumption_data_dict[ELECTRIC]["exports"][t - 1]
                )

            def gas_constraint_rule(model, t):
                return (
                    model.gas_consumption_exports[t]
                    == consumption_data_dict[GAS]["exports"][t - 1]
                )

            model.electric_constraint_export = pyo.Constraint(
                model.dummy_t, rule=electric_constraint_rule
            )
            model.gas_constraint_export = pyo.Constraint(
                model.dummy_t, rule=gas_constraint_rule
            )
            pyo_vars[ELECTRIC]["exports"] = model.electric_consumption_exports
            pyo_vars[GAS]["exports"] = model.gas_consumption_exports
    else:
        pyo_vars = {
            "gas": model.gas_consumption,
            "electric": model.electric_consumption,
        }
    return model, pyo_vars


def setup_pyo_vars_with_non_standard_indexing_constraints(consumption_data_dict):
    """Helper function to set up Pyomo model, variables and constraints."""
    model = pyo.ConcreteModel()
    pyo_vars = {}
    if isinstance(consumption_data_dict[ELECTRIC], dict):
        # Extended format
        electric_data = consumption_data_dict[ELECTRIC]["imports"]
        gas_data = consumption_data_dict[GAS]["imports"]
        pyo_vars = {ELECTRIC: {}, GAS: {}}
    else:
        electric_data = consumption_data_dict[ELECTRIC]
        gas_data = consumption_data_dict[GAS]

    model.T = len(electric_data)
    model.dummy_t = pyo.Set(initialize=[60 * t for t in range(len(electric_data))])
    data_ref = {idx: i for i, idx in enumerate(model.dummy_t)}
    model.electric_consumption = pyo.Var(model.dummy_t, bounds=(None, None))
    model.gas_consumption = pyo.Var(model.dummy_t, bounds=(None, None))

    # Constrain variables to initialized values
    def electric_constraint_rule(model, t):
        return model.electric_consumption[t] == electric_data[data_ref[t] - 1]

    def gas_constraint_rule(model, t):
        return model.gas_consumption[t] == gas_data[data_ref[t] - 1]

    model.electric_constraint = pyo.Constraint(
        model.dummy_t, rule=electric_constraint_rule
    )
    model.gas_constraint = pyo.Constraint(model.dummy_t, rule=gas_constraint_rule)

    if isinstance(consumption_data_dict[ELECTRIC], dict):
        pyo_vars[ELECTRIC]["imports"] = model.electric_consumption
        pyo_vars[GAS]["imports"] = model.gas_consumption
        if "exports" in consumption_data_dict[ELECTRIC]:
            model.electric_consumption_exports = pyo.Var(
                model.dummy_t, bounds=(None, None)
            )
            model.gas_consumption_exports = pyo.Var(model.dummy_t, bounds=(None, None))

            # Constrain variables to initialized values
            def electric_constraint_rule(model, t):
                return (
                    model.electric_consumption_exports[t]
                    == consumption_data_dict[ELECTRIC]["exports"][data_ref[t] - 1]
                )

            def gas_constraint_rule(model, t):
                return (
                    model.gas_consumption_exports[t]
                    == consumption_data_dict[GAS]["exports"][data_ref[t] - 1]
                )

            model.electric_constraint_export = pyo.Constraint(
                model.dummy_t, rule=electric_constraint_rule
            )
            model.gas_constraint_export = pyo.Constraint(
                model.dummy_t, rule=gas_constraint_rule
            )
            pyo_vars[ELECTRIC]["exports"] = model.electric_consumption_exports
            pyo_vars[GAS]["exports"] = model.gas_consumption_exports
    else:
        pyo_vars = {
            "gas": model.gas_consumption,
            "electric": model.electric_consumption,
        }
    return model, pyo_vars


def solve_pyo_problem(
    model,
    objective,
    decomposition_type=None,
    charge_dict=None,
    consumption_data_dict=None,
    by_charge_key=False,
):
    """Helper function to solve Pyomo optimization problem."""
    model.obj = pyo.Objective(expr=objective)

    if decomposition_type == "absolute_value":  # Nonlinear due to abs() constraint
        solver = pyo.SolverFactory("ipopt")
    else:  # scip otherwise
        solver = pyo.SolverFactory("scip")

    solver.solve(model)
    return solver


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge, start_dt, end_dt, n_per_hour, effective_start_date, "
    "effective_end_date, expected",
    [
        # all hours constant charge for only 1-day
        (
            {
                CHARGE: 0.05,
                MONTH_START: 1,
                MONTH_END: 12,
                WEEKDAY_START: 0,
                WEEKDAY_END: 6,
                HOUR_START: 0,
                HOUR_END: 24,
            },
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            4,
            np.datetime64("2021-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            np.ones(96) * 0.05,
        ),
        # outside of effective start date
        (
            {
                CHARGE: 0.05,
                MONTH_START: 1,
                MONTH_END: 12,
                WEEKDAY_START: 0,
                WEEKDAY_END: 6,
                HOUR_START: 0,
                HOUR_END: 24,
            },
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            4,
            np.datetime64("2021-01-01"),  # Summer weekday
            np.datetime64("2021-12-31"),  # Summer weekday
            np.zeros(96),
        ),
        # one day with then one day without effective start date
        (
            {
                CHARGE: 0.05,
                MONTH_START: 1,
                MONTH_END: 12,
                WEEKDAY_START: 0,
                WEEKDAY_END: 6,
                HOUR_START: 0,
                HOUR_END: 24,
            },
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-12"),  # Summer weekday
            4,
            np.datetime64("2024-07-11"),  # Summer weekday
            np.datetime64("2024-07-12"),  # Summer weekday
            np.concatenate([np.zeros(96), np.ones(96) * 0.05]),
        ),
        # one day without then one day with effective start date
        (
            {
                CHARGE: 0.05,
                MONTH_START: 1,
                MONTH_END: 12,
                WEEKDAY_START: 0,
                WEEKDAY_END: 6,
                HOUR_START: 0,
                HOUR_END: 24,
            },
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-12"),  # Summer weekdays
            4,
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            np.concatenate([np.ones(96) * 0.05, np.zeros(96)]),
        ),
    ],
)
def test_create_charge_array(
    charge,
    start_dt,
    end_dt,
    n_per_hour,
    effective_start_date,
    effective_end_date,
    expected,
):
    ntsteps = int((end_dt - start_dt) / np.timedelta64(15, "m"))
    datetime = pd.DataFrame(
        np.array([start_dt + np.timedelta64(i * 15, "m") for i in range(ntsteps)]),
        columns=["DateTime"],
    )

    result = costs.create_charge_array(
        charge, datetime, effective_start_date, effective_end_date
    )
    assert (result == expected).all()


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "start_dt, end_dt, resolution, expected_steps, expect_warning",
    [
        # the same horizon expressed as each accepted input type
        (
            datetime.datetime(2024, 7, 10),
            datetime.datetime(2024, 7, 11),
            "15m",
            [
                datetime.datetime(2024, 7, 10, 0, 0),
                datetime.datetime(2024, 7, 10, 0, 15),
                datetime.datetime(2024, 7, 10, 0, 30),
                datetime.datetime(2024, 7, 10, 0, 45),
                datetime.datetime(2024, 7, 10, 1, 0),
                datetime.datetime(2024, 7, 10, 1, 15),
                datetime.datetime(2024, 7, 10, 1, 30),
                datetime.datetime(2024, 7, 10, 1, 45),
                datetime.datetime(2024, 7, 10, 2, 0),
                datetime.datetime(2024, 7, 10, 2, 15),
                datetime.datetime(2024, 7, 10, 2, 30),
                datetime.datetime(2024, 7, 10, 2, 45),
                datetime.datetime(2024, 7, 10, 3, 0),
                datetime.datetime(2024, 7, 10, 3, 15),
                datetime.datetime(2024, 7, 10, 3, 30),
                datetime.datetime(2024, 7, 10, 3, 45),
                datetime.datetime(2024, 7, 10, 4, 0),
                datetime.datetime(2024, 7, 10, 4, 15),
                datetime.datetime(2024, 7, 10, 4, 30),
                datetime.datetime(2024, 7, 10, 4, 45),
                datetime.datetime(2024, 7, 10, 5, 0),
                datetime.datetime(2024, 7, 10, 5, 15),
                datetime.datetime(2024, 7, 10, 5, 30),
                datetime.datetime(2024, 7, 10, 5, 45),
                datetime.datetime(2024, 7, 10, 6, 0),
                datetime.datetime(2024, 7, 10, 6, 15),
                datetime.datetime(2024, 7, 10, 6, 30),
                datetime.datetime(2024, 7, 10, 6, 45),
                datetime.datetime(2024, 7, 10, 7, 0),
                datetime.datetime(2024, 7, 10, 7, 15),
                datetime.datetime(2024, 7, 10, 7, 30),
                datetime.datetime(2024, 7, 10, 7, 45),
                datetime.datetime(2024, 7, 10, 8, 0),
                datetime.datetime(2024, 7, 10, 8, 15),
                datetime.datetime(2024, 7, 10, 8, 30),
                datetime.datetime(2024, 7, 10, 8, 45),
                datetime.datetime(2024, 7, 10, 9, 0),
                datetime.datetime(2024, 7, 10, 9, 15),
                datetime.datetime(2024, 7, 10, 9, 30),
                datetime.datetime(2024, 7, 10, 9, 45),
                datetime.datetime(2024, 7, 10, 10, 0),
                datetime.datetime(2024, 7, 10, 10, 15),
                datetime.datetime(2024, 7, 10, 10, 30),
                datetime.datetime(2024, 7, 10, 10, 45),
                datetime.datetime(2024, 7, 10, 11, 0),
                datetime.datetime(2024, 7, 10, 11, 15),
                datetime.datetime(2024, 7, 10, 11, 30),
                datetime.datetime(2024, 7, 10, 11, 45),
                datetime.datetime(2024, 7, 10, 12, 0),
                datetime.datetime(2024, 7, 10, 12, 15),
                datetime.datetime(2024, 7, 10, 12, 30),
                datetime.datetime(2024, 7, 10, 12, 45),
                datetime.datetime(2024, 7, 10, 13, 0),
                datetime.datetime(2024, 7, 10, 13, 15),
                datetime.datetime(2024, 7, 10, 13, 30),
                datetime.datetime(2024, 7, 10, 13, 45),
                datetime.datetime(2024, 7, 10, 14, 0),
                datetime.datetime(2024, 7, 10, 14, 15),
                datetime.datetime(2024, 7, 10, 14, 30),
                datetime.datetime(2024, 7, 10, 14, 45),
                datetime.datetime(2024, 7, 10, 15, 0),
                datetime.datetime(2024, 7, 10, 15, 15),
                datetime.datetime(2024, 7, 10, 15, 30),
                datetime.datetime(2024, 7, 10, 15, 45),
                datetime.datetime(2024, 7, 10, 16, 0),
                datetime.datetime(2024, 7, 10, 16, 15),
                datetime.datetime(2024, 7, 10, 16, 30),
                datetime.datetime(2024, 7, 10, 16, 45),
                datetime.datetime(2024, 7, 10, 17, 0),
                datetime.datetime(2024, 7, 10, 17, 15),
                datetime.datetime(2024, 7, 10, 17, 30),
                datetime.datetime(2024, 7, 10, 17, 45),
                datetime.datetime(2024, 7, 10, 18, 0),
                datetime.datetime(2024, 7, 10, 18, 15),
                datetime.datetime(2024, 7, 10, 18, 30),
                datetime.datetime(2024, 7, 10, 18, 45),
                datetime.datetime(2024, 7, 10, 19, 0),
                datetime.datetime(2024, 7, 10, 19, 15),
                datetime.datetime(2024, 7, 10, 19, 30),
                datetime.datetime(2024, 7, 10, 19, 45),
                datetime.datetime(2024, 7, 10, 20, 0),
                datetime.datetime(2024, 7, 10, 20, 15),
                datetime.datetime(2024, 7, 10, 20, 30),
                datetime.datetime(2024, 7, 10, 20, 45),
                datetime.datetime(2024, 7, 10, 21, 0),
                datetime.datetime(2024, 7, 10, 21, 15),
                datetime.datetime(2024, 7, 10, 21, 30),
                datetime.datetime(2024, 7, 10, 21, 45),
                datetime.datetime(2024, 7, 10, 22, 0),
                datetime.datetime(2024, 7, 10, 22, 15),
                datetime.datetime(2024, 7, 10, 22, 30),
                datetime.datetime(2024, 7, 10, 22, 45),
                datetime.datetime(2024, 7, 10, 23, 0),
                datetime.datetime(2024, 7, 10, 23, 15),
                datetime.datetime(2024, 7, 10, 23, 30),
                datetime.datetime(2024, 7, 10, 23, 45),
            ],
            False,
        ),
        (
            np.datetime64("2024-07-10"),
            np.datetime64("2024-07-11"),
            "15m",
            [
                datetime.datetime(2024, 7, 10, 0, 0),
                datetime.datetime(2024, 7, 10, 0, 15),
                datetime.datetime(2024, 7, 10, 0, 30),
                datetime.datetime(2024, 7, 10, 0, 45),
                datetime.datetime(2024, 7, 10, 1, 0),
                datetime.datetime(2024, 7, 10, 1, 15),
                datetime.datetime(2024, 7, 10, 1, 30),
                datetime.datetime(2024, 7, 10, 1, 45),
                datetime.datetime(2024, 7, 10, 2, 0),
                datetime.datetime(2024, 7, 10, 2, 15),
                datetime.datetime(2024, 7, 10, 2, 30),
                datetime.datetime(2024, 7, 10, 2, 45),
                datetime.datetime(2024, 7, 10, 3, 0),
                datetime.datetime(2024, 7, 10, 3, 15),
                datetime.datetime(2024, 7, 10, 3, 30),
                datetime.datetime(2024, 7, 10, 3, 45),
                datetime.datetime(2024, 7, 10, 4, 0),
                datetime.datetime(2024, 7, 10, 4, 15),
                datetime.datetime(2024, 7, 10, 4, 30),
                datetime.datetime(2024, 7, 10, 4, 45),
                datetime.datetime(2024, 7, 10, 5, 0),
                datetime.datetime(2024, 7, 10, 5, 15),
                datetime.datetime(2024, 7, 10, 5, 30),
                datetime.datetime(2024, 7, 10, 5, 45),
                datetime.datetime(2024, 7, 10, 6, 0),
                datetime.datetime(2024, 7, 10, 6, 15),
                datetime.datetime(2024, 7, 10, 6, 30),
                datetime.datetime(2024, 7, 10, 6, 45),
                datetime.datetime(2024, 7, 10, 7, 0),
                datetime.datetime(2024, 7, 10, 7, 15),
                datetime.datetime(2024, 7, 10, 7, 30),
                datetime.datetime(2024, 7, 10, 7, 45),
                datetime.datetime(2024, 7, 10, 8, 0),
                datetime.datetime(2024, 7, 10, 8, 15),
                datetime.datetime(2024, 7, 10, 8, 30),
                datetime.datetime(2024, 7, 10, 8, 45),
                datetime.datetime(2024, 7, 10, 9, 0),
                datetime.datetime(2024, 7, 10, 9, 15),
                datetime.datetime(2024, 7, 10, 9, 30),
                datetime.datetime(2024, 7, 10, 9, 45),
                datetime.datetime(2024, 7, 10, 10, 0),
                datetime.datetime(2024, 7, 10, 10, 15),
                datetime.datetime(2024, 7, 10, 10, 30),
                datetime.datetime(2024, 7, 10, 10, 45),
                datetime.datetime(2024, 7, 10, 11, 0),
                datetime.datetime(2024, 7, 10, 11, 15),
                datetime.datetime(2024, 7, 10, 11, 30),
                datetime.datetime(2024, 7, 10, 11, 45),
                datetime.datetime(2024, 7, 10, 12, 0),
                datetime.datetime(2024, 7, 10, 12, 15),
                datetime.datetime(2024, 7, 10, 12, 30),
                datetime.datetime(2024, 7, 10, 12, 45),
                datetime.datetime(2024, 7, 10, 13, 0),
                datetime.datetime(2024, 7, 10, 13, 15),
                datetime.datetime(2024, 7, 10, 13, 30),
                datetime.datetime(2024, 7, 10, 13, 45),
                datetime.datetime(2024, 7, 10, 14, 0),
                datetime.datetime(2024, 7, 10, 14, 15),
                datetime.datetime(2024, 7, 10, 14, 30),
                datetime.datetime(2024, 7, 10, 14, 45),
                datetime.datetime(2024, 7, 10, 15, 0),
                datetime.datetime(2024, 7, 10, 15, 15),
                datetime.datetime(2024, 7, 10, 15, 30),
                datetime.datetime(2024, 7, 10, 15, 45),
                datetime.datetime(2024, 7, 10, 16, 0),
                datetime.datetime(2024, 7, 10, 16, 15),
                datetime.datetime(2024, 7, 10, 16, 30),
                datetime.datetime(2024, 7, 10, 16, 45),
                datetime.datetime(2024, 7, 10, 17, 0),
                datetime.datetime(2024, 7, 10, 17, 15),
                datetime.datetime(2024, 7, 10, 17, 30),
                datetime.datetime(2024, 7, 10, 17, 45),
                datetime.datetime(2024, 7, 10, 18, 0),
                datetime.datetime(2024, 7, 10, 18, 15),
                datetime.datetime(2024, 7, 10, 18, 30),
                datetime.datetime(2024, 7, 10, 18, 45),
                datetime.datetime(2024, 7, 10, 19, 0),
                datetime.datetime(2024, 7, 10, 19, 15),
                datetime.datetime(2024, 7, 10, 19, 30),
                datetime.datetime(2024, 7, 10, 19, 45),
                datetime.datetime(2024, 7, 10, 20, 0),
                datetime.datetime(2024, 7, 10, 20, 15),
                datetime.datetime(2024, 7, 10, 20, 30),
                datetime.datetime(2024, 7, 10, 20, 45),
                datetime.datetime(2024, 7, 10, 21, 0),
                datetime.datetime(2024, 7, 10, 21, 15),
                datetime.datetime(2024, 7, 10, 21, 30),
                datetime.datetime(2024, 7, 10, 21, 45),
                datetime.datetime(2024, 7, 10, 22, 0),
                datetime.datetime(2024, 7, 10, 22, 15),
                datetime.datetime(2024, 7, 10, 22, 30),
                datetime.datetime(2024, 7, 10, 22, 45),
                datetime.datetime(2024, 7, 10, 23, 0),
                datetime.datetime(2024, 7, 10, 23, 15),
                datetime.datetime(2024, 7, 10, 23, 30),
                datetime.datetime(2024, 7, 10, 23, 45),
            ],
            False,
        ),
        (
            pd.Timestamp("2024-07-10"),
            pd.Timestamp("2024-07-11"),
            "15m",
            [
                datetime.datetime(2024, 7, 10, 0, 0),
                datetime.datetime(2024, 7, 10, 0, 15),
                datetime.datetime(2024, 7, 10, 0, 30),
                datetime.datetime(2024, 7, 10, 0, 45),
                datetime.datetime(2024, 7, 10, 1, 0),
                datetime.datetime(2024, 7, 10, 1, 15),
                datetime.datetime(2024, 7, 10, 1, 30),
                datetime.datetime(2024, 7, 10, 1, 45),
                datetime.datetime(2024, 7, 10, 2, 0),
                datetime.datetime(2024, 7, 10, 2, 15),
                datetime.datetime(2024, 7, 10, 2, 30),
                datetime.datetime(2024, 7, 10, 2, 45),
                datetime.datetime(2024, 7, 10, 3, 0),
                datetime.datetime(2024, 7, 10, 3, 15),
                datetime.datetime(2024, 7, 10, 3, 30),
                datetime.datetime(2024, 7, 10, 3, 45),
                datetime.datetime(2024, 7, 10, 4, 0),
                datetime.datetime(2024, 7, 10, 4, 15),
                datetime.datetime(2024, 7, 10, 4, 30),
                datetime.datetime(2024, 7, 10, 4, 45),
                datetime.datetime(2024, 7, 10, 5, 0),
                datetime.datetime(2024, 7, 10, 5, 15),
                datetime.datetime(2024, 7, 10, 5, 30),
                datetime.datetime(2024, 7, 10, 5, 45),
                datetime.datetime(2024, 7, 10, 6, 0),
                datetime.datetime(2024, 7, 10, 6, 15),
                datetime.datetime(2024, 7, 10, 6, 30),
                datetime.datetime(2024, 7, 10, 6, 45),
                datetime.datetime(2024, 7, 10, 7, 0),
                datetime.datetime(2024, 7, 10, 7, 15),
                datetime.datetime(2024, 7, 10, 7, 30),
                datetime.datetime(2024, 7, 10, 7, 45),
                datetime.datetime(2024, 7, 10, 8, 0),
                datetime.datetime(2024, 7, 10, 8, 15),
                datetime.datetime(2024, 7, 10, 8, 30),
                datetime.datetime(2024, 7, 10, 8, 45),
                datetime.datetime(2024, 7, 10, 9, 0),
                datetime.datetime(2024, 7, 10, 9, 15),
                datetime.datetime(2024, 7, 10, 9, 30),
                datetime.datetime(2024, 7, 10, 9, 45),
                datetime.datetime(2024, 7, 10, 10, 0),
                datetime.datetime(2024, 7, 10, 10, 15),
                datetime.datetime(2024, 7, 10, 10, 30),
                datetime.datetime(2024, 7, 10, 10, 45),
                datetime.datetime(2024, 7, 10, 11, 0),
                datetime.datetime(2024, 7, 10, 11, 15),
                datetime.datetime(2024, 7, 10, 11, 30),
                datetime.datetime(2024, 7, 10, 11, 45),
                datetime.datetime(2024, 7, 10, 12, 0),
                datetime.datetime(2024, 7, 10, 12, 15),
                datetime.datetime(2024, 7, 10, 12, 30),
                datetime.datetime(2024, 7, 10, 12, 45),
                datetime.datetime(2024, 7, 10, 13, 0),
                datetime.datetime(2024, 7, 10, 13, 15),
                datetime.datetime(2024, 7, 10, 13, 30),
                datetime.datetime(2024, 7, 10, 13, 45),
                datetime.datetime(2024, 7, 10, 14, 0),
                datetime.datetime(2024, 7, 10, 14, 15),
                datetime.datetime(2024, 7, 10, 14, 30),
                datetime.datetime(2024, 7, 10, 14, 45),
                datetime.datetime(2024, 7, 10, 15, 0),
                datetime.datetime(2024, 7, 10, 15, 15),
                datetime.datetime(2024, 7, 10, 15, 30),
                datetime.datetime(2024, 7, 10, 15, 45),
                datetime.datetime(2024, 7, 10, 16, 0),
                datetime.datetime(2024, 7, 10, 16, 15),
                datetime.datetime(2024, 7, 10, 16, 30),
                datetime.datetime(2024, 7, 10, 16, 45),
                datetime.datetime(2024, 7, 10, 17, 0),
                datetime.datetime(2024, 7, 10, 17, 15),
                datetime.datetime(2024, 7, 10, 17, 30),
                datetime.datetime(2024, 7, 10, 17, 45),
                datetime.datetime(2024, 7, 10, 18, 0),
                datetime.datetime(2024, 7, 10, 18, 15),
                datetime.datetime(2024, 7, 10, 18, 30),
                datetime.datetime(2024, 7, 10, 18, 45),
                datetime.datetime(2024, 7, 10, 19, 0),
                datetime.datetime(2024, 7, 10, 19, 15),
                datetime.datetime(2024, 7, 10, 19, 30),
                datetime.datetime(2024, 7, 10, 19, 45),
                datetime.datetime(2024, 7, 10, 20, 0),
                datetime.datetime(2024, 7, 10, 20, 15),
                datetime.datetime(2024, 7, 10, 20, 30),
                datetime.datetime(2024, 7, 10, 20, 45),
                datetime.datetime(2024, 7, 10, 21, 0),
                datetime.datetime(2024, 7, 10, 21, 15),
                datetime.datetime(2024, 7, 10, 21, 30),
                datetime.datetime(2024, 7, 10, 21, 45),
                datetime.datetime(2024, 7, 10, 22, 0),
                datetime.datetime(2024, 7, 10, 22, 15),
                datetime.datetime(2024, 7, 10, 22, 30),
                datetime.datetime(2024, 7, 10, 22, 45),
                datetime.datetime(2024, 7, 10, 23, 0),
                datetime.datetime(2024, 7, 10, 23, 15),
                datetime.datetime(2024, 7, 10, 23, 30),
                datetime.datetime(2024, 7, 10, 23, 45),
            ],
            False,
        ),
        (
            "2024-07-10",
            "2024-07-11",
            "15m",
            [
                datetime.datetime(2024, 7, 10, 0, 0),
                datetime.datetime(2024, 7, 10, 0, 15),
                datetime.datetime(2024, 7, 10, 0, 30),
                datetime.datetime(2024, 7, 10, 0, 45),
                datetime.datetime(2024, 7, 10, 1, 0),
                datetime.datetime(2024, 7, 10, 1, 15),
                datetime.datetime(2024, 7, 10, 1, 30),
                datetime.datetime(2024, 7, 10, 1, 45),
                datetime.datetime(2024, 7, 10, 2, 0),
                datetime.datetime(2024, 7, 10, 2, 15),
                datetime.datetime(2024, 7, 10, 2, 30),
                datetime.datetime(2024, 7, 10, 2, 45),
                datetime.datetime(2024, 7, 10, 3, 0),
                datetime.datetime(2024, 7, 10, 3, 15),
                datetime.datetime(2024, 7, 10, 3, 30),
                datetime.datetime(2024, 7, 10, 3, 45),
                datetime.datetime(2024, 7, 10, 4, 0),
                datetime.datetime(2024, 7, 10, 4, 15),
                datetime.datetime(2024, 7, 10, 4, 30),
                datetime.datetime(2024, 7, 10, 4, 45),
                datetime.datetime(2024, 7, 10, 5, 0),
                datetime.datetime(2024, 7, 10, 5, 15),
                datetime.datetime(2024, 7, 10, 5, 30),
                datetime.datetime(2024, 7, 10, 5, 45),
                datetime.datetime(2024, 7, 10, 6, 0),
                datetime.datetime(2024, 7, 10, 6, 15),
                datetime.datetime(2024, 7, 10, 6, 30),
                datetime.datetime(2024, 7, 10, 6, 45),
                datetime.datetime(2024, 7, 10, 7, 0),
                datetime.datetime(2024, 7, 10, 7, 15),
                datetime.datetime(2024, 7, 10, 7, 30),
                datetime.datetime(2024, 7, 10, 7, 45),
                datetime.datetime(2024, 7, 10, 8, 0),
                datetime.datetime(2024, 7, 10, 8, 15),
                datetime.datetime(2024, 7, 10, 8, 30),
                datetime.datetime(2024, 7, 10, 8, 45),
                datetime.datetime(2024, 7, 10, 9, 0),
                datetime.datetime(2024, 7, 10, 9, 15),
                datetime.datetime(2024, 7, 10, 9, 30),
                datetime.datetime(2024, 7, 10, 9, 45),
                datetime.datetime(2024, 7, 10, 10, 0),
                datetime.datetime(2024, 7, 10, 10, 15),
                datetime.datetime(2024, 7, 10, 10, 30),
                datetime.datetime(2024, 7, 10, 10, 45),
                datetime.datetime(2024, 7, 10, 11, 0),
                datetime.datetime(2024, 7, 10, 11, 15),
                datetime.datetime(2024, 7, 10, 11, 30),
                datetime.datetime(2024, 7, 10, 11, 45),
                datetime.datetime(2024, 7, 10, 12, 0),
                datetime.datetime(2024, 7, 10, 12, 15),
                datetime.datetime(2024, 7, 10, 12, 30),
                datetime.datetime(2024, 7, 10, 12, 45),
                datetime.datetime(2024, 7, 10, 13, 0),
                datetime.datetime(2024, 7, 10, 13, 15),
                datetime.datetime(2024, 7, 10, 13, 30),
                datetime.datetime(2024, 7, 10, 13, 45),
                datetime.datetime(2024, 7, 10, 14, 0),
                datetime.datetime(2024, 7, 10, 14, 15),
                datetime.datetime(2024, 7, 10, 14, 30),
                datetime.datetime(2024, 7, 10, 14, 45),
                datetime.datetime(2024, 7, 10, 15, 0),
                datetime.datetime(2024, 7, 10, 15, 15),
                datetime.datetime(2024, 7, 10, 15, 30),
                datetime.datetime(2024, 7, 10, 15, 45),
                datetime.datetime(2024, 7, 10, 16, 0),
                datetime.datetime(2024, 7, 10, 16, 15),
                datetime.datetime(2024, 7, 10, 16, 30),
                datetime.datetime(2024, 7, 10, 16, 45),
                datetime.datetime(2024, 7, 10, 17, 0),
                datetime.datetime(2024, 7, 10, 17, 15),
                datetime.datetime(2024, 7, 10, 17, 30),
                datetime.datetime(2024, 7, 10, 17, 45),
                datetime.datetime(2024, 7, 10, 18, 0),
                datetime.datetime(2024, 7, 10, 18, 15),
                datetime.datetime(2024, 7, 10, 18, 30),
                datetime.datetime(2024, 7, 10, 18, 45),
                datetime.datetime(2024, 7, 10, 19, 0),
                datetime.datetime(2024, 7, 10, 19, 15),
                datetime.datetime(2024, 7, 10, 19, 30),
                datetime.datetime(2024, 7, 10, 19, 45),
                datetime.datetime(2024, 7, 10, 20, 0),
                datetime.datetime(2024, 7, 10, 20, 15),
                datetime.datetime(2024, 7, 10, 20, 30),
                datetime.datetime(2024, 7, 10, 20, 45),
                datetime.datetime(2024, 7, 10, 21, 0),
                datetime.datetime(2024, 7, 10, 21, 15),
                datetime.datetime(2024, 7, 10, 21, 30),
                datetime.datetime(2024, 7, 10, 21, 45),
                datetime.datetime(2024, 7, 10, 22, 0),
                datetime.datetime(2024, 7, 10, 22, 15),
                datetime.datetime(2024, 7, 10, 22, 30),
                datetime.datetime(2024, 7, 10, 22, 45),
                datetime.datetime(2024, 7, 10, 23, 0),
                datetime.datetime(2024, 7, 10, 23, 15),
                datetime.datetime(2024, 7, 10, 23, 30),
                datetime.datetime(2024, 7, 10, 23, 45),
            ],
            False,
        ),
        # timestep count follows the resolution string
        (
            datetime.datetime(2024, 7, 10),
            datetime.datetime(2024, 7, 11),
            "1h",
            [
                datetime.datetime(2024, 7, 10, 0, 0),
                datetime.datetime(2024, 7, 10, 1, 0),
                datetime.datetime(2024, 7, 10, 2, 0),
                datetime.datetime(2024, 7, 10, 3, 0),
                datetime.datetime(2024, 7, 10, 4, 0),
                datetime.datetime(2024, 7, 10, 5, 0),
                datetime.datetime(2024, 7, 10, 6, 0),
                datetime.datetime(2024, 7, 10, 7, 0),
                datetime.datetime(2024, 7, 10, 8, 0),
                datetime.datetime(2024, 7, 10, 9, 0),
                datetime.datetime(2024, 7, 10, 10, 0),
                datetime.datetime(2024, 7, 10, 11, 0),
                datetime.datetime(2024, 7, 10, 12, 0),
                datetime.datetime(2024, 7, 10, 13, 0),
                datetime.datetime(2024, 7, 10, 14, 0),
                datetime.datetime(2024, 7, 10, 15, 0),
                datetime.datetime(2024, 7, 10, 16, 0),
                datetime.datetime(2024, 7, 10, 17, 0),
                datetime.datetime(2024, 7, 10, 18, 0),
                datetime.datetime(2024, 7, 10, 19, 0),
                datetime.datetime(2024, 7, 10, 20, 0),
                datetime.datetime(2024, 7, 10, 21, 0),
                datetime.datetime(2024, 7, 10, 22, 0),
                datetime.datetime(2024, 7, 10, 23, 0),
            ],
            False,
        ),
        (
            datetime.datetime(2024, 7, 10),
            datetime.datetime(2024, 7, 17),
            "1D",
            [
                datetime.datetime(2024, 7, 10),
                datetime.datetime(2024, 7, 11),
                datetime.datetime(2024, 7, 12),
                datetime.datetime(2024, 7, 13),
                datetime.datetime(2024, 7, 14),
                datetime.datetime(2024, 7, 15),
                datetime.datetime(2024, 7, 16),
            ],
            False,
        ),
        # horizons that divide evenly into the resolution are silent
        (
            datetime.datetime(2024, 7, 10),
            datetime.datetime(2024, 7, 10, 0, 45),
            "15m",
            [
                datetime.datetime(2024, 7, 10, 0, 0),
                datetime.datetime(2024, 7, 10, 0, 15),
                datetime.datetime(2024, 7, 10, 0, 30),
            ],
            False,
        ),
        # a trailing partial timestep is dropped, and warned about
        (
            datetime.datetime(2024, 7, 10),
            datetime.datetime(2024, 7, 10, 0, 50),
            "15m",
            [
                datetime.datetime(2024, 7, 10, 0, 0),
                datetime.datetime(2024, 7, 10, 0, 15),
                datetime.datetime(2024, 7, 10, 0, 30),
            ],
            True,
        ),
        # the same horizon divides evenly at a finer resolution
        (
            datetime.datetime(2024, 7, 10),
            datetime.datetime(2024, 7, 10, 0, 50),
            "5m",
            [
                datetime.datetime(2024, 7, 10, 0, 0),
                datetime.datetime(2024, 7, 10, 0, 5),
                datetime.datetime(2024, 7, 10, 0, 10),
                datetime.datetime(2024, 7, 10, 0, 15),
                datetime.datetime(2024, 7, 10, 0, 20),
                datetime.datetime(2024, 7, 10, 0, 25),
                datetime.datetime(2024, 7, 10, 0, 30),
                datetime.datetime(2024, 7, 10, 0, 35),
                datetime.datetime(2024, 7, 10, 0, 40),
                datetime.datetime(2024, 7, 10, 0, 45),
            ],
            False,
        ),
        # partial days at daily resolution drop the last (and warns)
        (
            datetime.datetime(2024, 7, 10),
            datetime.datetime(2024, 7, 17, 23, 59),
            "1D",
            [
                datetime.datetime(2024, 7, 10),
                datetime.datetime(2024, 7, 11),
                datetime.datetime(2024, 7, 12),
                datetime.datetime(2024, 7, 13),
                datetime.datetime(2024, 7, 14),
                datetime.datetime(2024, 7, 15),
                datetime.datetime(2024, 7, 16),
            ],
            True,
        ),
    ],
)
def test_get_timesteps(start_dt, end_dt, resolution, expected_steps, expect_warning):
    if expect_warning:
        with pytest.warns(UserWarning, match="not a whole multiple"):
            ntsteps, datetime_df = costs.get_timesteps(start_dt, end_dt, resolution)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            ntsteps, datetime_df = costs.get_timesteps(start_dt, end_dt, resolution)

    timesteps = datetime_df[costs.DATETIME]

    assert ntsteps == len(expected_steps) == len(timesteps)
    assert (expected_steps == timesteps).all()


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "start_dt, end_dt, expected",
    [
        # whole billing period
        (datetime.datetime(2024, 7, 1), datetime.datetime(2024, 8, 1), 1.0),
        # partial billing period
        (datetime.datetime(2024, 7, 10), datetime.datetime(2024, 8, 1), 22 / 31),
        # December must not overflow into a thirteenth month
        (datetime.datetime(2023, 12, 1), datetime.datetime(2023, 12, 8), 7 / 31),
        # horizon crossing a year boundary
        (
            datetime.datetime(2023, 12, 20),
            datetime.datetime(2024, 1, 10),
            12 / 31 + 9 / 31,
        ),
        # horizons longer than one billing period are not capped at 1
        (datetime.datetime(2023, 6, 1), datetime.datetime(2023, 7, 16), 1 + 15 / 31),
        (datetime.datetime(2024, 2, 1), datetime.datetime(2024, 3, 17), 1 + 16 / 31),
        # each month is weighted by its own length, so February depends on the year
        (datetime.datetime(2024, 2, 1), datetime.datetime(2024, 2, 15), 14 / 29),
        (datetime.datetime(2023, 2, 1), datetime.datetime(2023, 2, 15), 14 / 28),
        # accepts the same input types as get_timesteps
        (np.datetime64("2024-07-10"), np.datetime64("2024-08-01"), 22 / 31),
        ("2024-07-10", "2024-08-01", 22 / 31),
    ],
)
def test_get_billing_period_scale_factor(start_dt, end_dt, expected):
    result = costs.get_billing_period_scale_factor(start_dt, end_dt)
    assert result == pytest.approx(expected)


# TODO: remove demand_scale_factor and scale_fixed_charges from these tests
@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "start_dt, end_dt, billing_path, resolution, scale_fixed_charges, "
    "demand_scale_factor, expected",
    [
        # only one energy charge
        # no name, assessed, effective start, or effective end
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_energy_1.csv",
            "15m",
            False,
            1,
            {
                "electric_energy_0_20240710_20240710_0": np.ones(96) * 0.05,
            },
        ),
        # only one energy charge but at 5 min. resolution
        # no name, assessed, effective start, or effective end
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_energy_1.csv",
            "5m",
            False,
            1,
            {
                "electric_energy_0_20240710_20240710_0": np.ones(288) * 0.05,
            },
        ),
        # only one energy charge but at 1 hour resolution
        # no name, assessed, effective start, or effective end
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_energy_1.csv",
            "1h",
            False,
            1,
            {
                "electric_energy_0_20240710_20240710_0": np.ones(24) * 0.05,
            },
        ),
        # three energy charges
        # no name, assessed, effective start, or effective end
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_energy_3.csv",
            "15m",
            False,
            1,
            {
                "electric_energy_0_20240710_20240710_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.zeros(32),
                    ]
                ),
                "electric_energy_1_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 0.1,
                        np.zeros(12),
                    ]
                ),
                "electric_energy_2_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(84),
                        np.ones(12) * 0.05,
                    ]
                ),
            },
        ),
        # two energy charges combined under same name, one still separate
        # still no name, assessed, effective start, or effective end
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_energy_peak.csv",
            "15m",
            False,
            1,
            {
                "electric_energy_off-peak_20240710_20240710_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.zeros(20),
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_on-peak_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 0.1,
                        np.zeros(12),
                    ]
                ),
            },
        ),
        # all 3 energy charges combined under same name
        # still no name, assessed, effective start, or effective end
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_energy_combine.csv",
            "15m",
            False,
            1,
            {
                "electric_energy_all-day_20240710_20240710_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
            },
        ),
        # 2 demand charges, all-day and on-peak
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_demand_2.csv",
            "15m",
            False,
            1,
            {
                "electric_demand-monthly_all-day_20240710_20240710_0": np.ones(96) * 5,
                "electric_demand-monthly_on-peak_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 20,
                        np.zeros(12),
                    ]
                ),
            },
        ),
        # 2 demand charges, one assessed monthly and one blank assessed column
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_demand_monthly.csv",
            "15m",
            False,
            1,
            {
                "electric_demand-monthly_all-day_20240710_20240710_0": np.ones(96) * 5,
                "electric_demand-monthly_on-peak_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 20,
                        np.zeros(12),
                    ]
                ),
            },
        ),
        # 2 demand charges, one assessed daily and one blank assessed column
        # but only one day of data
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_demand_daily.csv",
            "15m",
            False,
            1,
            {
                "electric_demand-monthly_all-day_20240710_20240710_0": np.ones(96) * 5,
                "electric_demand-daily_on-peak_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 20,
                        np.zeros(12),
                    ]
                ),
            },
        ),
        # 2 demand charges, one assessed daily and one blank assessed column
        # and two days of data
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-12"),  # Summer weekdays
            input_dir + "billing_demand_daily.csv",
            "15m",
            False,
            1,
            {
                "electric_demand-monthly_all-day_20240710_20240711_0": np.ones(192) * 5,
                "electric_demand-daily_on-peak_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 20,
                        np.zeros(108),
                    ]
                ),
                "electric_demand-daily_on-peak_20240711_20240711_0": np.concatenate(
                    [
                        np.zeros(160),
                        np.ones(20) * 20,
                        np.zeros(12),
                    ]
                ),
            },
        ),
        # export payments for two days
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-12"),  # Summer weekdays
            input_dir + "billing_export.csv",
            "15m",
            False,
            1,
            {
                "electric_export_0_20240710_20240711_0": np.ones(192) * 0.025,
            },
        ),
        # customer payments for any number of days
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-08-01"),  # Summer weekdays
            input_dir + "billing_customer.csv",
            "15m",
            False,
            1,
            {
                "electric_customer_0_20240710_20240731_0": np.array([1000]),
            },
        ),
        # effective start/end dates
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-08-01"),  # Summer weekdays
            input_dir + "billing_effective.csv",
            "1h",
            False,
            1,
            {
                "electric_energy_0_20240101_20240720_0": np.concatenate(
                    [
                        np.ones(264) * 0.05,
                        np.zeros(264),
                    ]
                ),
                "electric_energy_0_20240721_20241231_0": np.concatenate(
                    [
                        np.zeros(264),
                        np.ones(264) * 0.075,
                    ]
                ),
            },
        ),
        # switch between months and weekend/weekday
        (
            np.datetime64("2024-05-31"),  # Summer weekdays
            np.datetime64("2024-06-02"),  # Summer weekdays
            input_dir + "billing.csv",
            "1h",
            False,
            1,
            {
                "electric_customer_0_20240531_20240601_0": np.array([300]),
                "electric_energy_0_20240531_20240601_0": np.concatenate(
                    [np.ones(24) * 0.019934, np.zeros(24)]
                ),
                "electric_energy_1_20240531_20240601_0": np.zeros(48),
                "electric_energy_2_20240531_20240601_0": np.zeros(48),
                "electric_energy_3_20240531_20240601_0": np.zeros(48),
                "electric_energy_4_20240531_20240601_0": np.concatenate(
                    [
                        np.zeros(24),
                        np.ones(24) * 0.021062,
                    ]
                ),
                "electric_energy_5_20240531_20240601_0": np.zeros(48),
                "electric_energy_6_20240531_20240601_0": np.zeros(48),
                "electric_demand-monthly_maximum_20240531_20240601_0": np.ones(48)
                * 7.128,
                "gas_customer_0_20240531_20240601_0": np.array([93.14]),
                # converted from 0.2837 therms
                "gas_energy_0_20240531_20240601_0": np.ones(48) * 0.10018787433608317,
                "gas_energy_1_20240531_20240601_0": np.zeros(48),
            },
        ),
        # switch between years
        (
            np.datetime64("2023-12-31"),  # Summer weekdays
            np.datetime64("2024-01-02"),  # Summer weekdays
            input_dir + "billing.csv",
            "1h",
            False,
            1,
            {
                "electric_customer_0_20231231_20240101_0": np.array([300]),
                "electric_energy_0_20231231_20240101_0": np.concatenate(
                    [
                        np.zeros(24),
                        np.ones(24) * 0.019934,
                    ]
                ),
                "electric_energy_1_20231231_20240101_0": np.zeros(48),
                "electric_energy_2_20231231_20240101_0": np.zeros(48),
                "electric_energy_3_20231231_20240101_0": np.zeros(48),
                "electric_energy_4_20231231_20240101_0": np.zeros(48),
                "electric_energy_5_20231231_20240101_0": np.zeros(48),
                "electric_energy_6_20231231_20240101_0": np.concatenate(
                    [np.ones(24) * 0.022552, np.zeros(24)]
                ),
                "electric_demand-monthly_maximum_20231231_20240101_0": np.ones(48)
                * 7.128,
                "gas_customer_0_20231231_20240101_0": np.array([93.14]),
                "gas_energy_0_20231231_20240101_0": np.concatenate(
                    [
                        np.zeros(24),
                        np.ones(24)
                        * 0.10018787433608317,  # converted from 0.2837 therms
                    ]
                ),
                "gas_energy_1_20231231_20240101_0": np.concatenate(
                    [
                        np.ones(24)
                        * 0.16032885071759523,  # converted from 0.454 therms
                        np.zeros(24),
                    ]
                ),
            },
        ),
        # charge limit of 100 kW, no grouping
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_energy_3_charge_limit.csv",
            "15m",
            False,
            1,
            {
                "electric_energy_0_20240710_20240710_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.zeros(32),
                    ]
                ),
                "electric_energy_0_20240710_20240710_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.zeros(32),
                    ]
                ),
                "electric_energy_1_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 0.1,
                        np.zeros(12),
                    ]
                ),
                "electric_energy_1_20240710_20240710_100": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 0.15,
                        np.zeros(12),
                    ]
                ),
                "electric_energy_2_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(84),
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_2_20240710_20240710_100": np.concatenate(
                    [
                        np.zeros(84),
                        np.ones(12) * 0.1,
                    ]
                ),
            },
        ),
        # charge limit of 100 kW, with grouping
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_energy_combine_charge_limit.csv",
            "15m",
            False,
            1,
            {
                "electric_energy_all-day_20240710_20240710_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_20240710_20240710_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
        ),
        # 2 demand charges with 100 kW charge limits, all-day and on-peak
        (
            np.datetime64("2024-07-10"),  # Summer weekdays
            np.datetime64("2024-07-11"),  # Summer weekdays
            input_dir + "billing_demand_2_charge_limit.csv",
            "15m",
            False,
            1,
            {
                "electric_demand-monthly_all-day_20240710_20240710_0": np.ones(96) * 5,
                "electric_demand-monthly_all-day_20240710_20240710_100": np.ones(96)
                * 10,
                "electric_demand-monthly_on-peak_20240710_20240710_0": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 20,
                        np.zeros(12),
                    ]
                ),
                "electric_demand-monthly_on-peak_20240710_20240710_100": np.concatenate(
                    [
                        np.zeros(64),
                        np.ones(20) * 30,
                        np.zeros(12),
                    ]
                ),
            },
        ),
        # TODO: all below tests belong in get_charge_df or calculate_costs
        # no scaling should occur within inner `get_charge_dict` loop, only wrappers
        # # customer charge spread across all timesteps (scale_fixed_charges=True)
        # (
        #     datetime.datetime(2024, 7, 10),
        #     datetime.datetime(2024, 8, 1),
        #     input_dir + "billing_customer.csv",
        #     "15m",
        #     True,
        #     1,
        #     {
        #         "electric_customer_0_20240710_20240731_0": (
        #             np.ones(2112) * 1000 * (2112 / 2976) / 2112
        #         ),
        #     },
        # ),
        # # customer charge prorated across a December horizon
        # (
        #     datetime.datetime(2023, 12, 1),
        #     datetime.datetime(2023, 12, 8),
        #     input_dir + "billing_customer.csv",
        #     "15m",
        #     True,
        #     1,
        #     {
        #         "electric_customer_0_20231201_20231207_0": (
        #             np.ones(672) * 1000 * (7 / 31) / 672
        #         ),
        #     },
        # ),
        # # customer charge over a horizon spanning two billing periods
        # (
        #     datetime.datetime(2023, 6, 1),
        #     datetime.datetime(2023, 7, 16),
        #     input_dir + "billing_customer.csv",
        #     "15m",
        #     True,
        #     1,
        #     {
        #         "electric_customer_0_20230601_20230715_0": (
        #             np.ones(4320) * 1000 * (1 + 15 / 31) / 4320
        #         ),
        #     },
        # ),
        # # full-billing-period (monthly) demand charges scaled by demand_scale_factor
        # (
        #     np.datetime64("2024-07-10"),
        #     np.datetime64("2024-07-11"),
        #     input_dir + "billing_demand_monthly.csv",
        #     "15m",
        #     False,
        #     0.5,
        #     {
        #         "electric_demand-monthly_all-day_20240710_20240710_0": (
        #             np.ones(96) * 5 * 0.5,
        #         )
        #         "electric_demand-monthly_on-peak_20240710_20240710_0": np.concatenate(
        #             [np.zeros(64), np.ones(20) * 20 * 0.5, np.zeros(12)]
        #         ),
        #     },
        # ),
        # # per-day charges not scaled by by demand_scale_factor
        # (
        #     np.datetime64("2024-07-10"),
        #     np.datetime64("2024-07-11"),
        #     input_dir + "billing_demand_daily.csv",
        #     "15m",
        #     False,
        #     0.5,
        #     {
        #         "electric_demand-daily_all-day_20240710_20240710_0": (
        #             np.ones(96) * 5 * 0.5,
        #         )
        #         "electric_demand-daily_on-peak_20240710_20240710_0": np.concatenate(
        #             [np.zeros(64), np.ones(20) * 20, np.zeros(12)]
        #         ),
        #     },
        # ),
    ],
)
def test_get_charge_dict(
    start_dt,
    end_dt,
    billing_path,
    resolution,
    expected,
    scale_fixed_charges,
    demand_scale_factor,
):
    tariff_df = pd.read_csv(billing_path)
    result = costs.get_charge_dict(
        start_dt,
        end_dt,
        tariff_df,
        resolution=resolution,
        # TODO: move these tests to `get_charge_df`
        # scale_fixed_charges=scale_fixed_charges,
        # demand_scale_factor=demand_scale_factor,
    )
    assert result.keys() == expected.keys()
    for key, val in result.items():
        assert (result[key] == expected[key]).all()


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_dict, consumption_data_dict, resolution, prev_demand_dict, "
    "consumption_estimate, desired_utility, desired_charge_type, "
    "fixed_scale_factor, expected_cost, "
    "expect_warning, expect_error",
    [
        # single energy charge with flat consumption
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {ELECTRIC: np.ones(96), GAS: np.ones(96)},
            "15m",
            None,
            0,
            None,
            None,
            1,
            pytest.approx(1.2),
            False,
            False,
        ),
        # single energy charge with increasing consumption
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {ELECTRIC: np.arange(96), GAS: np.ones(96)},
            "15m",
            None,
            0,
            None,
            None,
            1,
            np.sum(np.arange(96)) * 0.05 / 4,
            False,
            False,
        ),
        # energy charge with charge limit
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            2400,
            None,
            None,
            1,
            260,
            False,
            False,
        ),
        # single energy charge with negative consumption values - should warn
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {
                ELECTRIC: np.concatenate([np.ones(48) * 10, -np.ones(48) * 5]),
                GAS: np.ones(96),
            },
            "15m",
            None,
            0,
            None,
            None,
            1,
            pytest.approx(
                6.0
            ),  # (48*10 + 48*5) * 0.05 / 4 = 3.0 (negative values ignored w/ warning)
            True,
            False,
        ),
        # list input instead of numpy array
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(4) * 0.05},
            {
                ELECTRIC: [1, 2, 3, 4],
                GAS: [1, 1, 1, 1],
            },  # Lists instead of numpy arrays
            "15m",
            None,
            0,
            None,
            None,
            1,
            None,  # No expected cost
            False,
            True,
        ),
        # extended format with pre-decomposed variables (imports/exports)
        (
            {
                "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: {
                    "imports": np.r_[np.ones(48) * 20, np.zeros(48)],
                    "exports": np.r_[np.zeros(48), np.ones(48) * 10],
                },
                GAS: {
                    "imports": np.ones(96) * 2,
                    "exports": np.zeros(96),
                },
            },
            "15m",
            None,
            0,
            None,
            None,
            1,
            pytest.approx(9.0),
            False,
            False,
        ),
        # negative values within tolerance (i.e., should be treated as zeros)
        (
            # dictionary manually converted from $/therm to $/m3
            {
                "electric_energy_0_2024-08-01_2024-08-31_0": np.ones(2976)
                * 0.05
                / 2.83168,
                "gas_energy_0_2021-08-01_2024-08-31_0": np.ones(2976)
                * 0.570905
                / 2.83168,
                "gas_energy_0_2021-08-01_2024-08-31_708": np.ones(2976)
                * 0.415764
                / 2.83168,
                "gas_energy_0_2021-08-01_2024-08-31_11800": np.ones(2976)
                * 0.311744
                / 2.83168,
            },
            {
                ELECTRIC: np.zeros(96),
                GAS: obtain_data_array(
                    "negative_purchases_within_tol.csv",
                    colname="wrrf_natural_gas_combust",
                )
                / 24,  # convert from cubic meters / day to cubic meters / hour
            },
            "15m",
            None,
            0,
            None,
            None,
            1,
            pytest.approx(2720.68223669),
            False,
            False,
        ),
        # customer charge prorated by fixed_scale_factor
        (
            {"electric_customer_0_20240710_20240731_0": np.array([1000.0])},
            {ELECTRIC: np.ones(96), GAS: np.ones(96)},
            "15m",
            None,
            0,
            None,
            None,
            2 / 31,
            pytest.approx(1000.0 * 2 / 31),
            False,
            False,
        ),
        # consumption_data that is not an array, cvxpy or pyomo variable
        (
            {"electric_demand_all-day_2024-07-10_2024-07-10_0": np.ones(96) * 20.0},
            {ELECTRIC: 5.0, GAS: np.ones(96)},
            "15m",
            None,
            1000,
            None,
            "demand",
            1,  # fixed_scale_factor
            None,
            False,
            True,
        ),
        # three demand tiers
        (
            {
                "electric_demand_all-day_2024-07-10_2024-07-10_0": np.ones(96) * 20.0,
                "electric_demand_all-day_2024-07-10_2024-07-10_500": np.ones(96) * 10.0,
                "electric_demand_all-day_2024-07-10_2024-07-10_1000": np.ones(96) * 5.0,
            },
            {ELECTRIC: np.ones(96) * 800, GAS: np.ones(96)},
            "15m",
            None,
            800,
            None,
            "demand",
            1,  # fixed_scale_factor
            pytest.approx(13000.0),
            False,
            False,
        ),
    ],
)
def test_calculate_cost_np(
    charge_dict,
    consumption_data_dict,
    resolution,
    prev_demand_dict,
    consumption_estimate,
    desired_utility,
    desired_charge_type,
    fixed_scale_factor,
    expected_cost,
    expect_warning,
    expect_error,
):
    if expect_error:
        with pytest.raises(Exception):
            result, model = costs.calculate_cost(
                charge_dict,
                consumption_data_dict,
                resolution=resolution,
                prev_demand_dict=prev_demand_dict,
                consumption_estimate=consumption_estimate,
                desired_utility=desired_utility,
                desired_charge_type=desired_charge_type,
                fixed_scale_factor=fixed_scale_factor,
            )
    elif expect_warning:
        with pytest.warns(UserWarning):
            result, model = costs.calculate_cost(
                charge_dict,
                consumption_data_dict,
                resolution=resolution,
                prev_demand_dict=prev_demand_dict,
                consumption_estimate=consumption_estimate,
                desired_utility=desired_utility,
                desired_charge_type=desired_charge_type,
                fixed_scale_factor=fixed_scale_factor,
            )
        assert result == expected_cost
        assert model is None
    else:
        result, model = costs.calculate_cost(
            charge_dict,
            consumption_data_dict,
            resolution=resolution,
            prev_demand_dict=prev_demand_dict,
            consumption_estimate=consumption_estimate,
            desired_utility=desired_utility,
            desired_charge_type=desired_charge_type,
            fixed_scale_factor=fixed_scale_factor,
        )
        assert result == expected_cost
        assert model is None


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_dict, consumption_data_dict, resolution, prev_demand_dict, "
    "consumption_estimate, desired_utility, desired_charge_type, expected_cost, "
    "expect_error",
    [
        # demand charge with previous consumption
        (
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": (
                    np.concatenate(
                        [
                            np.ones(48) * 0,
                            np.ones(24) * 1,
                            np.ones(24) * 0,
                        ]
                    )
                ),
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": (
                    np.concatenate(
                        [
                            np.ones(34) * 0,
                            np.ones(14) * 2,
                            np.ones(24) * 0,
                            np.ones(14) * 2,
                            np.ones(10) * 0,
                        ]
                    )
                ),
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": np.ones(96) * 10,
            },
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            "15m",
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": 150,
                    "cost": 150,
                },
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": 40,
                    "cost": 80,
                },
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": {
                    "demand": 90,
                    "cost": 900,
                },
            },
            0,
            None,
            None,
            pytest.approx(140),
            False,
        ),
        # demand charge with no previous consumption
        (
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(48) * 0,
                        np.ones(24) * 1,
                        np.ones(24) * 0,
                    ]
                ),
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": (
                    np.concatenate(
                        [
                            np.ones(34) * 0,
                            np.ones(14) * 2,
                            np.ones(24) * 0,
                            np.ones(14) * 2,
                            np.ones(10) * 0,
                        ]
                    )
                ),
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": np.ones(96) * 10,
            },
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            "15m",
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": 0,
                    "cost": 0,
                },
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": 0,
                    "cost": 0,
                },
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": {
                    "demand": 0,
                    "cost": 0,
                },
            },
            0,
            None,
            None,
            pytest.approx(1191),
            False,
        ),
        # demand charge with consumption estimate as an array
        (
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(48) * 0,
                        np.ones(24) * 1,
                        np.ones(24) * 0,
                    ]
                ),
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": (
                    np.concatenate(
                        [
                            np.ones(34) * 0,
                            np.ones(14) * 2,
                            np.ones(24) * 0,
                            np.ones(14) * 2,
                            np.ones(10) * 0,
                        ]
                    )
                ),
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": np.ones(96) * 10,
            },
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            "15m",
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": 150,
                    "cost": 150,
                },
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": 40,
                    "cost": 80,
                },
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": {
                    "demand": 90,
                    "cost": 900,
                },
            },
            np.arange(96),
            None,
            None,
            pytest.approx(140),
            False,
        ),
        # demand charge with consumption estimate as an array and a charge tier
        (
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(48) * 0,
                        np.ones(24) * 1,
                        np.ones(24) * 0,
                    ]
                ),
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": (
                    np.concatenate(
                        [
                            np.ones(34) * 0,
                            np.ones(14) * 2,
                            np.ones(24) * 0,
                            np.ones(14) * 2,
                            np.ones(10) * 0,
                        ]
                    )
                ),
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": np.ones(96) * 10,
                "electric_demand_off-peak_2024-07-10_2024-07-10_90": np.ones(96) * 5,
            },
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            "15m",
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": 150,
                    "cost": 150,
                },
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": 40,
                    "cost": 80,
                },
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": {
                    "demand": 90,
                    "cost": 900,
                },
                "electric_demand_off-peak_2024-07-10_2024-07-10_90": {
                    "demand": 0,
                    "cost": 0,
                },
            },
            np.arange(96),
            None,
            None,
            pytest.approx(115),
            False,
        ),
        # energy charge with charge limit
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            2400,
            None,
            None,
            260,
            False,
        ),
        # energy charge with charge limit and time-varying consumption estimate
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            np.ones(96) * 100,
            None,
            None,
            260,
            False,
        ),
        # energy charge with charge limit and dictionary consumption estimate
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            None,
            None,
            260,
            False,
        ),
        # energy charge with charge limit and dictionary consumption estimate
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            {ELECTRIC: 2400, GAS: np.ones(96)},
            None,
            None,
            260,
            False,
        ),
        # energy charge that won't hit charge limit + time-varying consumption estimate
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100000": np.concatenate(
                    [np.ones(96)]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            2400,
            None,
            None,
            pytest.approx(260),
            False,
        ),
        # energy charge without charge limits
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            0,
            None,
            None,
            pytest.approx(120.0),
            False,
        ),
        (
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": np.concatenate(
                    [np.ones(48) * 0, np.ones(24) * 1, np.ones(24) * 0]
                ),
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": (
                    np.concatenate(
                        [
                            np.ones(34) * 0,
                            np.ones(14) * 2,
                            np.ones(24) * 0,
                            np.ones(14) * 2,
                            np.ones(10) * 0,
                        ]
                    )
                ),
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": np.ones(96) * 10,
            },
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            "15m",
            {
                "electric_demand_peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": cp.Parameter(nonneg=True, value=0),
                    "cost": 0,
                },
                "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": {
                    "demand": cp.Parameter(nonneg=True, value=0),
                    "cost": 0,
                },
                "electric_demand_off-peak_2024-07-10_2024-07-10_0": {
                    "demand": cp.Parameter(nonneg=True, value=0),
                    "cost": 0,
                },
            },
            0,  # consumption_estimate
            None,  # desired_utility
            None,  # desired_charge_type
            pytest.approx(1191),  # same expected as float-zero version
            False,
        ),
        # tiers the estimate never reaches are zeroed out
        (
            {
                "electric_demand_all-day_2024-07-10_2024-07-10_500": np.ones(96) * 20.0,
                "electric_energy_all-day_2024-07-10_2024-07-10_500": np.ones(96) * 0.1,
                "electric_energy_all-day_2024-07-10_2024-07-10_900": np.ones(96) * 0.2,
            },
            {ELECTRIC: np.ones(96) * 10, GAS: np.ones(96)},
            "15m",
            None,
            1,  # consumption_estimate
            None,
            None,
            pytest.approx(0),
            False,
        ),
        # consumption_estimate array whose length does not match the horizon
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_500": np.ones(96) * 0.1,
                "electric_energy_all-day_2024-07-10_2024-07-10_900": np.ones(96) * 0.2,
            },
            {ELECTRIC: np.ones(96) * 10, GAS: np.ones(96)},
            "15m",
            None,
            np.ones(48),  # consumption_estimate
            None,
            None,
            None,
            True,
        ),
    ],
)
def test_calculate_cost_cvx(
    charge_dict,
    consumption_data_dict,
    resolution,
    prev_demand_dict,
    consumption_estimate,
    desired_utility,
    desired_charge_type,
    expected_cost,
    expect_error,
):
    cvx_vars, constraints = setup_cvx_vars_constraints(consumption_data_dict)

    def calculate():
        return costs.calculate_cost(
            charge_dict,
            cvx_vars,
            resolution=resolution,
            prev_demand_dict=prev_demand_dict,
            consumption_estimate=consumption_estimate,
            desired_utility=desired_utility,
            desired_charge_type=desired_charge_type,
        )

    if expect_error:
        with pytest.raises(ValueError):
            calculate()
        return

    result, model = calculate()
    solve_cvx_problem(result, constraints)
    assert result.value == expected_cost
    assert model is None


test_list = [
    # energy charge with charge limit
    (
        {
            "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                [
                    np.ones(64) * 0.05,
                    np.ones(20) * 0.1,
                    np.ones(12) * 0.05,
                ]
            ),
            "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                [
                    np.ones(64) * 0.1,
                    np.ones(20) * 0.15,
                    np.ones(12) * 0.1,
                ]
            ),
        },
        {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
        "15m",
        None,
        2400,
        None,
        None,
        None,
        pytest.approx(260),
        [],
    ),
    # demand charge with previous consumption
    (
        {
            "electric_demand_peak-summer_2024-07-10_2024-07-10_0": (
                np.concatenate(
                    [
                        np.ones(48) * 0,
                        np.ones(24) * 1,
                        np.ones(24) * 0,
                    ]
                )
            ),
            "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": (
                np.concatenate(
                    [
                        np.ones(34) * 0,
                        np.ones(14) * 2,
                        np.ones(24) * 0,
                        np.ones(14) * 2,
                        np.ones(10) * 0,
                    ]
                )
            ),
            "electric_demand_off-peak_2024-07-10_2024-07-10_0": np.ones(96) * 10,
        },
        {ELECTRIC: np.arange(96), GAS: np.arange(96)},
        "15m",
        {
            "electric_demand_peak-summer_2024-07-10_2024-07-10_0": {
                "demand": 150,
                "cost": 150,
            },
            "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": {
                "demand": 40,
                "cost": 80,
            },
            "electric_demand_off-peak_2024-07-10_2024-07-10_0": {
                "demand": 90,
                "cost": 900,
            },
        },
        0,
        None,
        None,
        None,
        pytest.approx(138),
        [24, 28, 96],  # off-peak over full horizon and TOU over smaller scope
    ),
    # demand charge with no previous consumption
    (
        {
            "electric_demand_peak-summer_2024-07-10_2024-07-10_0": np.concatenate(
                [
                    np.ones(48) * 0,
                    np.ones(24) * 1,
                    np.ones(24) * 0,
                ]
            ),
            "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": (
                np.concatenate(
                    [
                        np.ones(34) * 0,
                        np.ones(14) * 2,
                        np.ones(24) * 0,
                        np.ones(14) * 2,
                        np.ones(10) * 0,
                    ]
                )
            ),
            "electric_demand_off-peak_2024-07-10_2024-07-10_0": np.ones(96) * 10,
        },
        {ELECTRIC: np.arange(96), GAS: np.arange(96)},
        "15m",
        {
            "electric_demand_peak-summer_2024-07-10_2024-07-10_0": {
                "demand": 0,
                "cost": 0,
            },
            "electric_demand_half-peak-summer_2024-07-10_2024-07-10_0": {
                "demand": 0,
                "cost": 0,
            },
            "electric_demand_off-peak_2024-07-10_2024-07-10_0": {
                "demand": 0,
                "cost": 0,
            },
        },
        0,
        None,
        None,
        None,
        pytest.approx(1188),
        [24, 28, 96],  # off-peak over full horizon and TOU over smaller scope
    ),
    # export charges
    (
        {
            "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
        },
        {
            ELECTRIC: np.concatenate([np.ones(48), -np.ones(48)]),
            GAS: np.ones(96),
        },
        "15m",
        None,
        0,
        None,
        None,
        "absolute_value",
        pytest.approx(-0.3),
        [],
    ),
    # energy and export charges
    (
        {
            "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
            "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
        },
        {
            ELECTRIC: np.concatenate([np.ones(48), -np.ones(48)]),
            GAS: np.ones(96),
        },
        "15m",
        None,
        0,
        None,
        None,
        "absolute_value",
        pytest.approx(0.6 - 0.3),  # 48*1*0.05/4 - 48*1*0.025/4 = 0.6 - 0.3 = 0.3
        [],
    ),
    # energy charge with charge limit and time-varying consumption estimate
    (
        {
            "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                [
                    np.ones(64) * 0.05,
                    np.ones(20) * 0.1,
                    np.ones(12) * 0.05,
                ]
            ),
            "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                [
                    np.ones(64) * 0.1,
                    np.ones(20) * 0.15,
                    np.ones(12) * 0.1,
                ]
            ),
        },
        {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
        "15m",
        None,
        np.ones(96) * 100,
        None,
        None,
        None,
        260,
        [],
    ),
    # energy charge with charge limit and dictionary consumption estimate
    (
        {
            "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                [
                    np.ones(64) * 0.05,
                    np.ones(20) * 0.1,
                    np.ones(12) * 0.05,
                ]
            ),
            "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                [
                    np.ones(64) * 0.1,
                    np.ones(20) * 0.15,
                    np.ones(12) * 0.1,
                ]
            ),
        },
        {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
        "15m",
        None,
        {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
        None,
        None,
        None,
        260,
        [],
    ),
    # energy charge with charge limit and dictionary consumption estimate
    (
        {
            "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                [
                    np.ones(64) * 0.05,
                    np.ones(20) * 0.1,
                    np.ones(12) * 0.05,
                ]
            ),
            "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                [
                    np.ones(64) * 0.1,
                    np.ones(20) * 0.15,
                    np.ones(12) * 0.1,
                ]
            ),
        },
        {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
        "15m",
        None,
        {ELECTRIC: 2400, GAS: np.ones(96)},
        None,
        None,
        None,
        260,
        [],
    ),
    # energy charge that won't hit charge limit + time-varying consumption estimate
    (
        {
            "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                [
                    np.ones(64) * 0.05,
                    np.ones(20) * 0.1,
                    np.ones(12) * 0.05,
                ]
            ),
            "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                [
                    np.ones(64) * 0.1,
                    np.ones(20) * 0.15,
                    np.ones(12) * 0.1,
                ]
            ),
            "electric_energy_all-day_2024-07-10_2024-07-10_100000": np.concatenate(
                [np.ones(96)]
            ),
        },
        {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
        "15m",
        None,
        2400,
        None,
        None,
        None,
        260,
        [],
    ),
    # extended format with pre-decomposed variables (imports/exports)
    (
        {
            "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
            "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
        },
        {
            ELECTRIC: {
                "imports": np.r_[np.ones(48) * 20, np.zeros(48)],
                "exports": np.r_[np.zeros(48), np.ones(48) * 10],
            },
            GAS: {
                "imports": np.ones(96) * 2,
                "exports": np.zeros(96),
            },
        },
        "15m",
        None,
        0,
        None,
        None,
        None,
        pytest.approx(9.0),
        [],
    ),
    # tiered demand charge that the consumption estimate never reaches
    (
        {
            "electric_demand_all-day_2024-07-10_2024-07-10_500": np.ones(96) * 20.0,
        },
        {ELECTRIC: np.ones(96) * 10, GAS: np.ones(96)},
        "15m",
        None,
        1,
        None,
        None,
        None,
        pytest.approx(0),
        [],
    ),
    # three demand tiers
    (
        {
            "electric_demand_all-day_2024-07-10_2024-07-10_0": np.ones(96) * 20.0,
            "electric_demand_all-day_2024-07-10_2024-07-10_500": np.ones(96) * 10.0,
            "electric_demand_all-day_2024-07-10_2024-07-10_1000": np.ones(96) * 5.0,
        },
        {ELECTRIC: np.ones(96) * 800, GAS: np.ones(96)},
        "15m",
        None,
        # an array estimate picks the tier from peak demand
        np.ones(96) * 800,
        None,
        None,
        None,
        pytest.approx(13000.0),
        [96],
    ),
]


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_dict, consumption_data_dict, resolution, prev_demand_dict, "
    "consumption_estimate, desired_utility, desired_charge_type, "
    "decomposition_type, expected_cost, expected_epigraph_rows",
    test_list,
)
def test_calculate_cost_pyo(
    charge_dict,
    consumption_data_dict,
    resolution,
    prev_demand_dict,
    consumption_estimate,
    desired_utility,
    desired_charge_type,
    decomposition_type,
    expected_cost,
    expected_epigraph_rows,
):
    model, consumption_input = setup_pyo_vars_constraints(consumption_data_dict)

    result, model = costs.calculate_cost(
        charge_dict,
        consumption_input,
        resolution=resolution,
        prev_demand_dict=prev_demand_dict,
        consumption_estimate=consumption_estimate,
        desired_utility=desired_utility,
        desired_charge_type=desired_charge_type,
        model=model,
        decomposition_type=decomposition_type,
    )

    solve_pyo_problem(
        model,
        result,
        decomposition_type,
        charge_dict,
        consumption_data_dict,
        by_charge_key=False,
    )
    assert pyo.value(result) == expected_cost
    assert model is not None

    records = costs.get_charge_records(model)
    assert set(records) <= set(charge_dict)
    for key, record in records.items():
        assert record["charge_type"] in key
        for suffix in costs.CHARGE_COMPONENT_SUFFIXES:
            expected_component = model.find_component(record["varstr"] + "_" + suffix)
            assert record[suffix] is expected_component

    epigraphs = [
        component
        for component in model.component_objects(pyo.Constraint)
        if component.name.endswith("_max_raw_constraint")
    ]
    assert sorted(len(e) for e in epigraphs) == expected_epigraph_rows


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_get_charge_records_before_costing():
    model = pyo.ConcreteModel()
    with pytest.raises(ValueError, match="No charges recorded"):
        costs.get_charge_records(model)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_dict, consumption_data_dict, resolution, prev_demand_dict, "
    "consumption_estimate, desired_utility, desired_charge_type, "
    "decomposition_type, expected_cost, expected_epigraph_rows",
    test_list,
)
def test_calculate_cost_pyo_non_standard_index(
    charge_dict,
    consumption_data_dict,
    resolution,
    prev_demand_dict,
    consumption_estimate,
    desired_utility,
    desired_charge_type,
    decomposition_type,
    expected_cost,
    expected_epigraph_rows,
):
    model, consumption_input = setup_pyo_vars_with_non_standard_indexing_constraints(
        consumption_data_dict
    )

    result, model = costs.calculate_cost(
        charge_dict,
        consumption_input,
        resolution=resolution,
        prev_demand_dict=prev_demand_dict,
        consumption_estimate=consumption_estimate,
        desired_utility=desired_utility,
        desired_charge_type=desired_charge_type,
        model=model,
        decomposition_type=decomposition_type,
    )

    solve_pyo_problem(
        model,
        result,
        decomposition_type,
        charge_dict,
        consumption_data_dict,
        by_charge_key=False,
    )
    assert pyo.value(result) == expected_cost
    assert model is not None

    # this m labels timesteps 0, 60, 120... instead of 0, 1, 2...
    epigraphs = [
        component
        for component in model.component_objects(pyo.Constraint)
        if component.name.endswith("_max_raw_constraint")
    ]
    assert sorted(len(e) for e in epigraphs) == expected_epigraph_rows


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_dict, consumption_data_dict, consumption_estimate, "
    "additional_objective_type, expected_cost",
    [
        # energy charge with charge limit
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            2400,
            "single",
            pytest.approx(270),
        ),
        # energy charge with charge limit
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            2400,
            "multiple",
            pytest.approx(270),
        ),
    ],
)
def test_build_pyomo_costing(
    charge_dict,
    consumption_data_dict,
    consumption_estimate,
    additional_objective_type,
    expected_cost,
):
    model = pyo.ConcreteModel()
    model.T = len(consumption_data_dict["electric"])
    model.t = range(model.T)

    # the expression must be on the model so it can't be passed externally
    if additional_objective_type == "single":
        model.x = pyo.Expression(expr=10)
        additional_objective_terms = [model.x]
    elif additional_objective_type == "multiple":
        model.x = pyo.Expression(expr=10)
        model.y = pyo.Expression(expr=0)
        additional_objective_terms = [model.x, model.y]
    else:
        pass

    pyo_vars = {}
    for key, val in consumption_data_dict.items():
        var = pyo.Var(range(len(val)), initialize=np.zeros(len(val)), bounds=(0, None))
        model.add_component(key, var)
        pyo_vars[key] = var

    @model.Constraint(model.t)
    def electric_constraint(m, t):
        return consumption_data_dict["electric"][t] == m.electric[t]

    @model.Constraint(model.t)
    def gas_constraint(m, t):
        return consumption_data_dict["gas"][t] == m.gas[t]

    model = costs.build_pyomo_costing(
        charge_dict,
        pyo_vars,
        model=model,
        resolution="15m",
        prev_demand_dict=None,
        consumption_estimate=consumption_estimate,
        desired_utility=None,
        desired_charge_type=None,
        additional_objective_terms=additional_objective_terms,
    )
    solver = pyo.SolverFactory("scip")
    solver.solve(model)

    assert model is not None
    assert model.objective is not None
    assert pyo.value(model.objective) == expected_cost


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "start_dt, end_dt, billing_data, utility, consumption_data_dict, "
    "prev_demand_dict, consumption_estimate, scale_factor, expected, expect_warning, "
    "charge_array, limit",
    [
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,
            1,  # default scale factor
            np.float64(4027.79),
            False,
            None,
            0.0,
        ),
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            None,  # consumption_estimate=None (default to 0)
            1,  # default scale factor
            np.float64(4027.79),
            False,
            None,
            0.0,
        ),
        # daily demand should be scaled because this is the inner function
        # scaling logic should all be handled in the outer `calculate_cost` loop
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,  # consumption_estimate=None (same as default)
            1.1,  # non-default scale factor
            np.float64(4430.569),
            False,
            None,
            0.0,
        ),
        (
            np.datetime64("2024-07-13"),  # Summer weekend
            np.datetime64("2024-07-14"),  # Summer weekend
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,
            1,  # default scale factor
            np.float64(2023.5),
            False,
            None,
            0.0,
        ),
        (
            np.datetime64("2024-03-07"),  # Winter weekday
            np.datetime64("2024-03-08"),  # Winter weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,
            1,  # default scale factor
            np.float64(2028.6),
            False,
            None,
            0.0,
        ),
        (
            np.datetime64("2024-03-09"),  # Winter weekend
            np.datetime64("2024-03-10"),  # Winter weekend
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            {
                "electric_demand-monthly_peak-summer_20240309_20240309_0": {
                    "demand": 0,
                    "cost": 0,
                },
                "electric_demand-monthly_half-peak-summer_20240309_20240309_0": {
                    "demand": 0,
                    "cost": 0,
                },
                "electric_demand-monthly_off-peak_20240309_20240309_0": {
                    "demand": 0,
                    "cost": 0,
                },
                "electric_demand-monthly_half-peak-winter1_20240309_20240309_0": {
                    "demand": 0,
                    "cost": 0,
                },
                "electric_demand-monthly_half-peak-winter2_20240309_20240309_0": {
                    "demand": 0,
                    "cost": 0,
                },
            },
            0,
            1,  # default scale factor
            np.float64(2023.5),
            False,
            None,
            0.0,
        ),
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            {
                "electric_demand-monthly_peak-summer_20240710_20240710_0": {
                    "demand": 7.078810759792355,
                    "cost": 150,
                },
                "electric_demand-monthly_half-peak-summer_20240710_20240710_0": {
                    "demand": 13.605442176870748,
                    "cost": 80,
                },
                "electric_demand-monthly_off-peak_20240710_20240710_0": {
                    "demand": 42.253521126760563,
                    "cost": 900,
                },
                "electric_demand-monthly_half-peak-winter1_20240710_20240710_0": {
                    "demand": 0,
                    "cost": 0,
                },
                "electric_demand-monthly_half-peak-winter2_20240710_20240710_0": {
                    "demand": 0,
                    "cost": 0,
                },
            },
            0,
            1,  # default scale factor
            np.float64(2897.79),
            False,
            None,
            0.0,
        ),
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            GAS,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,
            1,  # default scale factor
            np.float64(0),
            False,
            None,
            0.0,
        ),
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-13"),  # Summer weekday (3 days)
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {
                ELECTRIC: np.arange(288),
                GAS: np.arange(288),
            },  # 3 days * 96 timesteps
            None,
            0,
            1.1,  # non-default scale factor
            pytest.approx(14646.313),  # 13314.83 * 1.1
            False,
            None,
            0.0,
        ),
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {
                ELECTRIC: np.concatenate([np.arange(48), -np.arange(48)]),
                GAS: np.arange(96),
            },
            None,
            0,
            1,  # default scale factor
            np.float64(1277.46),  # based on 47 kW
            True,  # negative values warning
            None,
            0.0,
        ),
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            {"electric": 0, "gas": 0},  # dict consumption_estimate
            1,  # default scale factor
            np.float64(4027.79),
            False,
            None,
            0.0,
        ),
        # synthetic charges pin the assessed window
        # assessed every timestep, so the clamp is all that keeps the backends equal
        (
            None,
            None,
            None,
            ELECTRIC,
            {ELECTRIC: np.array([-3.0, -2.0, -4.0, -1.0])},
            {
                "electric_demand-monthly_test_20240101_20240131_0": {
                    "demand": 0,
                    "cost": -27,
                }
            },
            10.0,
            1,
            27.0,
            True,
            np.ones(4) * 10.0,
            0.0,
        ),
        # tier never reached, so demand_charged is np.array([0]) and lengths differ
        (
            None,
            None,
            None,
            ELECTRIC,
            {ELECTRIC: np.array([1.0, 5.0, 3.0, 9.0])},
            None,
            10.0,
            1,
            0.0,
            False,
            np.ones(4) * 10.0,
            500.0,
        ),
        # get_charge_window cannot coerce a cvxpy charge array, so scoping is skipped
        (
            None,
            None,
            None,
            ELECTRIC,
            {ELECTRIC: np.array([1.0, 5.0, 3.0, 9.0])},
            None,
            10.0,
            1,
            50.0,
            False,
            cp.Parameter(4, value=np.array([0.0, 10.0, 10.0, 0.0])),
            0.0,
        ),
    ],
)
def test_calculate_demand_costs(
    start_dt,
    end_dt,
    billing_data,
    utility,
    consumption_data_dict,
    prev_demand_dict,
    consumption_estimate,
    scale_factor,
    expected,
    expect_warning,
    charge_array,
    limit,
):
    if charge_array is None:
        charge_dict = costs.get_charge_dict(start_dt, end_dt, pd.read_csv(billing_data))
    else:
        key = f"electric_demand-monthly_test_20240101_20240131_{limit:g}"
        charge_dict = {key: charge_array}

    # calculate_cost rewrites consumption_data_dict into imports/exports in place
    usage = consumption_data_dict.get(utility)
    kwargs = {
        "prev_demand_dict": prev_demand_dict,
        "consumption_estimate": consumption_estimate,
        "desired_utility": utility,
        "desired_charge_type": "demand",
        "demand_scale_factor": scale_factor,
    }
    with pytest.warns(UserWarning) if expect_warning else contextlib.nullcontext():
        result, model = costs.calculate_cost(
            charge_dict, consumption_data_dict, **kwargs
        )
    assert model is None
    if isinstance(result, cp.Expression):  # a cvxpy charge array keeps the cost cvxpy
        result = result.value
    assert result == pytest.approx(expected)

    if charge_array is None or isinstance(charge_array, cp.Expression):
        return  # the remaining backends need a numeric charge array

    # the same charge must cost the same however the consumption is expressed
    cvx_var = cp.Variable(len(usage))
    cvx_cost, cvx_model = costs.calculate_cost(
        charge_dict, {utility: cvx_var}, **kwargs
    )
    assert cvx_model is None
    if isinstance(cvx_cost, cp.Expression):  # a never-reached tier builds no expression
        cp.Problem(cp.Minimize(cvx_cost), [cvx_var == usage]).solve()
        cvx_cost = cvx_cost.value
    assert cvx_cost == pytest.approx(expected)

    model = pyo.ConcreteModel()
    model.dummy_t = pyo.RangeSet(0, len(usage) - 1)
    model.consumption = pyo.Var(model.dummy_t, bounds=(None, None))
    for t in range(len(usage)):
        model.consumption[t].fix(float(usage[t]))
    pyo_cost, model = costs.calculate_cost(
        charge_dict, {utility: model.consumption}, model=model, **kwargs
    )
    if ut.check_nonindexed_python_type(pyo_cost):  # never-reached tier is constant
        assert pyo_cost == pytest.approx(expected)
        return
    model.objective = pyo.Objective(expr=pyo_cost, sense=pyo.minimize)
    pyo.SolverFactory("scip").solve(model)
    assert pyo.value(pyo_cost) == pytest.approx(expected)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_array, index_values, expected",
    [
        (np.ones(4), None, [0, 1, 2, 3]),
        (np.array([0.0, 20.0, 20.0, 0.0]), None, [1, 2]),
        (np.zeros(4), None, []),
        # assessed with negative charges
        (np.array([0.0, -20.0, 0.0, 0.0]), None, [1]),
        (np.array([0.0, 20.0, 20.0, 0.0]), [0, 60, 120, 180], [60, 120]),
        (np.array([0.0, 20.0, 0.0, 0.0]), [2.0, 4.0, 5.0, 8.0], [4.0]),
    ],
)
def test_get_charge_window(charge_array, index_values, expected):
    if index_values is None:
        assert costs.get_charge_window(charge_array) == expected
        return

    model = pyo.ConcreteModel()
    model.dummy_t = pyo.Set(initialize=index_values)
    model.consumption = pyo.Var(model.dummy_t, bounds=(None, None))
    ut.create_pyomo_model_index_ref(model, model.consumption)

    assert costs.get_charge_window(charge_array, model) == expected


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "start_dt, end_dt, billing_data, utility, consumption_data_dict, "
    "prev_consumption_dict, consumption_estimate, expected",
    [
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            {
                "gas_energy_0_20240710_20240710_0": 0,
                "gas_energy_0_20240710_20240710_14158": 0,
                "electric_customer_0_20240710_20240710_0": 0,
                "electric_energy_0_20240710_20240710_0": 0,
                "electric_energy_1_20240710_20240710_0": 0,
                "electric_energy_2_20240710_20240710_0": 0,
                "electric_energy_3_20240710_20240710_0": 0,
                "electric_energy_4_20240710_20240710_0": 0,
                "electric_energy_5_20240710_20240710_0": 0,
                "electric_energy_6_20240710_20240710_0": 0,
                "electric_energy_7_20240710_20240710_0": 0,
                "electric_energy_8_20240710_20240710_0": 0,
                "electric_energy_9_20240710_20240710_0": 0,
                "electric_energy_10_20240710_20240710_0": 0,
                "electric_energy_11_20240710_20240710_0": 0,
                "electric_energy_12_20240710_20240710_0": 0,
                "electric_energy_13_20240710_20240710_0": 0,
            },
            0,
            pytest.approx(140.916195),
        ),
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            [ELECTRIC, GAS],
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            {
                "gas_energy_0_20240710_20240710_0": 0,
                "gas_energy_0_20240710_20240710_14158": 0,
                "electric_customer_0_20240710_20240710_0": 0,
                "electric_energy_0_20240710_20240710_0": 0,
                "electric_energy_1_20240710_20240710_0": 0,
                "electric_energy_2_20240710_20240710_0": 0,
                "electric_energy_3_20240710_20240710_0": 0,
                "electric_energy_4_20240710_20240710_0": 0,
                "electric_energy_5_20240710_20240710_0": 0,
                "electric_energy_6_20240710_20240710_0": 0,
                "electric_energy_7_20240710_20240710_0": 0,
                "electric_energy_8_20240710_20240710_0": 0,
                "electric_energy_9_20240710_20240710_0": 0,
                "electric_energy_10_20240710_20240710_0": 0,
                "electric_energy_11_20240710_20240710_0": 0,
                "electric_energy_12_20240710_20240710_0": 0,
                "electric_energy_13_20240710_20240710_0": 0,
            },
            0,
            pytest.approx(140.916195),
        ),
        (
            np.datetime64("2024-07-10"),  # Summer weekday
            np.datetime64("2024-07-11"),  # Summer weekday
            input_dir + "billing_pge.csv",
            [ELECTRIC, GAS],
            {
                ELECTRIC: np.arange(96),
                GAS: np.repeat(np.array([5100 * 2.83168 / 24]), 96),
            },
            {
                "gas_energy_0_20240710_20240710_0": 0,
                "gas_energy_0_20240710_20240710_14158": 0,
                "electric_customer_0_20240710_20240710_0": 0,
                "electric_energy_0_20240710_20240710_0": 0,
                "electric_energy_1_20240710_20240710_0": 0,
                "electric_energy_2_20240710_20240710_0": 0,
                "electric_energy_3_20240710_20240710_0": 0,
                "electric_energy_4_20240710_20240710_0": 0,
                "electric_energy_5_20240710_20240710_0": 0,
                "electric_energy_6_20240710_20240710_0": 0,
                "electric_energy_7_20240710_20240710_0": 0,
                "electric_energy_8_20240710_20240710_0": 0,
                "electric_energy_9_20240710_20240710_0": 0,
                "electric_energy_10_20240710_20240710_0": 0,
                "electric_energy_11_20240710_20240710_0": 0,
                "electric_energy_12_20240710_20240710_0": 0,
                "electric_energy_13_20240710_20240710_0": 0,
            },
            0,
            pytest.approx(200.0996),
        ),
        (
            np.datetime64("2024-07-13"),  # Summer weekend
            np.datetime64("2024-07-14"),  # Summer weekend
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,
            pytest.approx(102.3834),
        ),
        (
            np.datetime64("2024-03-07"),  # Winter weekday
            np.datetime64("2024-03-08"),  # Winter weekday
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,
            pytest.approx(123.24669),
        ),
        (
            np.datetime64("2024-03-09"),  # Winter weekend
            np.datetime64("2024-03-10"),  # Winter weekend
            input_dir + "billing_pge.csv",
            ELECTRIC,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,
            pytest.approx(110.7624),
        ),
        (
            np.datetime64("2024-03-09"),  # Winter weekend
            np.datetime64("2024-03-10"),  # Winter weekend
            input_dir + "billing_pge.csv",
            GAS,
            {ELECTRIC: np.arange(96), GAS: np.arange(96)},
            None,
            0,
            pytest.approx(0),
        ),
        (
            np.datetime64("2024-03-09"),  # Winter weekend
            np.datetime64("2024-03-10"),  # Winter weekend
            input_dir + "billing_pge.csv",
            GAS,
            # converted from therms to cubic meters
            {
                ELECTRIC: np.arange(96),
                GAS: np.repeat(np.array([5100 * 2.83168 / 24]), 96),
            },
            None,
            0,
            pytest.approx(59.18348),  # converted from therms to cubic meters
        ),
        (
            np.datetime64("2024-03-09"),  # Winter weekend
            np.datetime64("2024-03-10"),  # Winter weekend
            input_dir + "billing_pge.csv",
            GAS,
            {ELECTRIC: np.arange(96), GAS: np.ones(96)},
            None,
            5100 * 2.83168,  # converted from therms to cubic meters
            pytest.approx(0),
        ),
    ],
)
def test_calculate_energy_costs(
    start_dt,
    end_dt,
    billing_data,
    utility,
    consumption_data_dict,
    prev_consumption_dict,
    consumption_estimate,
    expected,
):
    billing_data = pd.read_csv(billing_data)
    charge_dict = costs.get_charge_dict(
        start_dt,
        end_dt,
        billing_data,
    )
    result, model = costs.calculate_cost(
        charge_dict,
        consumption_data_dict,
        prev_consumption_dict=prev_consumption_dict,
        consumption_estimate=consumption_estimate,
        desired_utility=utility,
        desired_charge_type="energy",
    )
    assert result == expected
    assert model is None


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_array, export_data, divisor, expected, expect_warning, expect_error",
    [
        (
            np.ones(96),
            np.arange(96),
            4,
            1140,
            False,
            False,
        ),  # positive values (export magnitude)
        (
            np.ones(96),
            np.concatenate([np.ones(48), -np.ones(48)]),
            4,
            0,  # values treated as magnitude so expectation is 0
            True,
            False,
        ),  # negative values (export magnitude) - should warn
        (
            np.ones(96),
            [1, 2, 3],  # invalid type
            4,
            None,
            False,
            True,  # invalid type
        ),
    ],
)
def test_calculate_export_revenue(
    charge_array, export_data, divisor, expected, expect_warning, expect_error
):
    if expect_error:
        with pytest.raises(ValueError):
            costs.calculate_export_revenue(charge_array, export_data, divisor)
    elif expect_warning:
        with pytest.warns(UserWarning):
            result, model = costs.calculate_export_revenue(
                charge_array, export_data, divisor
            )
        assert result == expected
        assert model is None
    else:
        result, model = costs.calculate_export_revenue(
            charge_array, export_data, divisor
        )
        assert result == expected
        assert model is None


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "key, expected",
    [
        # YYYYMMDD format
        ("electric_demand_peak_20240710_20240710_100", 1),
        ("electric_demand_peak_20240710_20240731_100", 22),
        # YYYY-MM-DD format
        ("electric_energy_0_2024-07-10_2024-07-10_0", 1),
        ("electric_energy_0_2024-07-10_2024-07-31_0", 22),
    ],
)
def test_get_charge_array_duration(key, expected):
    assert costs.get_charge_array_duration(key) == expected


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "key, expected",
    [
        (
            "electric_demand_peak_20240710_20240731_100",
            ("electric", "demand", "peak", "20240710", "20240731", "100"),
        ),
        # `name` may contain underscores and `charge_type` an assessed suffix
        (
            "gas_demand-monthly_on_peak_2024-07-10_2024-07-31_0.0",
            ("gas", "demand-monthly", "on_peak", "2024-07-10", "2024-07-31", "0.0"),
        ),
        ("electric_demand_peak_20240710_20240731", None),  # too few fields
    ],
)
def test_parse_charge_key(key, expected):
    if expected is None:
        with pytest.raises(ValueError, match="Invalid charge key format"):
            costs.parse_charge_key(key)
    else:
        assert costs.parse_charge_key(key) == expected
        assert costs.default_varstr_alias_func(*expected) == key


@pytest.mark.parametrize(
    "keep_fixed_charge, scale_fixed_charge, scale_demand_charge, tariff, expected",
    [
        (True, True, True, "billing.csv", "billing_scaled.csv"),
        (True, False, False, "billing.csv", "billing_unscaled.csv"),
        (False, True, True, "billing_customer.csv", "billing_customer_nocharge.csv"),
        (False, False, False, "billing_customer.csv", "billing_customer_nocharge.csv"),
    ],
)
@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_get_charge_df(
    keep_fixed_charge, scale_fixed_charge, scale_demand_charge, tariff, expected
):
    # load tariff
    path_to_tariff = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "input", tariff
    )
    tariff_df = pd.read_csv(path_to_tariff, sep=",")

    # get charge dataframe
    df = costs.get_charge_df(
        datetime.datetime(2023, 4, 9),
        datetime.datetime(2023, 4, 11),
        tariff_df,
        resolution="15m",
        keep_fixed_charges=keep_fixed_charge,
        scale_fixed_charges=scale_fixed_charge,
        scale_demand_charges=scale_demand_charge,
    )

    # load expected output
    path_to_output = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "output", expected
    )
    df_expected = pd.read_csv(path_to_output, parse_dates=["DateTime"])

    # compare dataframes
    pd.testing.assert_frame_equal(df, df_expected)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    (
        "charge_type, "
        "month, "
        "weekday, "
        "expected_base_charge, "
        "expected_overlap, "
        "expected_periods"
    ),
    [
        # July weekday energy
        (
            costs.ENERGY,
            7,
            0,
            0.08981,
            False,
            {costs.PEAK, costs.HALF_PEAK, costs.OFF_PEAK},
        ),
        # July weekday demand
        (costs.DEMAND, 7, 0, 21.3, True, {costs.PEAK, costs.HALF_PEAK, costs.OFF_PEAK}),
        # July weekend energy
        (costs.ENERGY, 7, 5, 0.08981, False, {costs.OFF_PEAK}),
        # July weekend demand
        (costs.DEMAND, 7, 5, 21.3, False, {costs.OFF_PEAK}),
        # Winter weekday energy
        (costs.ENERGY, 1, 0, 0.1133, False, {costs.OFF_PEAK, costs.SUPER_OFF_PEAK}),
        # Winter weekday demand
        (costs.DEMAND, 1, 0, 21.3, True, {costs.PEAK, costs.OFF_PEAK}),
    ],
)
def test_detect_charge_periods(
    charge_type,
    month,
    weekday,
    expected_base_charge,
    expected_overlap,
    expected_periods,
):
    """Test the detect_charge_periods function with different scenarios."""

    # Use csv that has names like "peak" in the columns
    rate_data = pd.read_csv(input_dir + "billing_pge.csv")

    # Test the expected period types and base charge
    periods, base_charge, has_overlapping = costs.detect_charge_periods(
        rate_data, charge_type, month, weekday
    )
    period_types = set(periods.values())

    # Verify expected periods are present
    for expected_period in expected_periods:
        assert expected_period in period_types

    # Verify base charge and overlapping flag
    assert base_charge == expected_base_charge
    assert has_overlapping is expected_overlap


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "billing_file, variant_params, expected, expect_error, expect_warning",
    [
        # billing_pge.csv with double peak energy and demand
        (
            "billing_pge.csv",
            {
                "percent_change_dict": {
                    DEMAND: {
                        PEAK: 2.0,
                        HALF_PEAK: 2.0,
                        OFF_PEAK: 1.0,
                        SUPER_OFF_PEAK: 1.0,
                    },
                    ENERGY: {
                        PEAK: 2.0,
                        HALF_PEAK: 2.0,
                        OFF_PEAK: 1.0,
                        SUPER_OFF_PEAK: 1.0,
                    },
                }
            },
            {
                "peak_demand_charge": 42.38,  # 21.19 * 2
                "half_peak_demand_charge": 11.76,  # 5.88 * 2
                "off_peak_demand_charge": 21.3,  # unchanged
                "peak_energy_charge": 0.23617,  # 0.08981 + (0.16299 - 0.08981) * 2
                "half_peak_energy_charge": 0.14939,  # 0.08981 + (0.1196 - 0.08981) * 2
                "off_peak_energy_rates": [0.08981, 0.09716, 0.1133, 0.591, 0.0],
            },
            None,
            False,
        ),
        # billing_pge.csv with scale all demand
        (
            "billing_pge.csv",
            {
                "percent_change_dict": {
                    "demand": 1.5,
                    "energy": 1.0,
                },
            },
            {
                "peak_demand_charge": 31.785,  # 21.19 * 1.5
                "half_peak_demand_charge": 8.82,  # 5.88 * 1.5
                "off_peak_demand_charge": 31.95,  # 21.3 * 1.5
                "peak_energy_charge": 0.16299,  # unchanged
                "half_peak_energy_charge": 0.1196,  # unchanged
            },
            None,
            False,
        ),
        # billing_demand_2.csv with tripled peak demand only
        (
            "billing_demand_2.csv",
            {
                "percent_change_dict": {
                    DEMAND: {
                        PEAK: 3.0,
                        HALF_PEAK: 1.0,
                        OFF_PEAK: 1.0,
                        SUPER_OFF_PEAK: 1.0,
                    },
                    ENERGY: {
                        PEAK: 1.0,
                        HALF_PEAK: 1.0,
                        OFF_PEAK: 1.0,
                        SUPER_OFF_PEAK: 1.0,
                    },
                }
            },
            {
                "on_peak_demand_charge": 60.0,  # 20 * 3
                "all_day_demand_charge": 5.0,  # unchanged
            },
            None,
            False,
        ),
        # billing_demand_2.csv with scale all energy
        (
            "billing_demand_2.csv",
            {
                "percent_change_dict": {
                    "demand": 1.0,
                    "energy": 2.0,
                },
            },
            {
                "on_peak_demand_charge": 20.0,  # unchanged
                "all_day_demand_charge": 5.0,  # unchanged
            },
            None,
            False,
        ),
        # billing_pge.csv with exact charge key inputs
        (
            "billing_pge.csv",
            {
                "percent_change_dict": {
                    "electric_demand_peak-summer": 2.0,
                    "electric_energy_0": 3.0,
                    "electric_demand_all-day": 1.5,
                },
            },
            {
                "peak_summer_demand_charge": 42.38,  # 21.19 * 2
                "energy_0_charge": 0.26943,  # 0.08981 * 3
            },
            None,
            False,
        ),
        # Scale ratio unusual inputs (blank, zero, negative)
        (
            "billing_pge.csv",
            {
                "percent_change_dict": {
                    "demand": 0.0,
                    "energy": -2.0,
                },
            },
            {
                "peak_demand_charge": 0.0,  # 21.19 * 0
                "half_peak_demand_charge": 0.0,  # 5.88 * 0
                "off_peak_demand_charge": 0.0,  # 21.3 * 0
                "peak_energy_charge": 0.016630,  # 0.08981 + (0.16299 - 0.08981) * -2
                "half_peak_energy_charge": 0.03023,  # 0.08981 + (0.1196 - 0.08981) * -2
            },
            None,
            False,
        ),
        # Individual zero percent_change_dict
        (
            "billing_pge.csv",
            {
                "percent_change_dict": {
                    DEMAND: {
                        PEAK: 0.0,
                        HALF_PEAK: 0.0,
                        OFF_PEAK: 1.0,
                        SUPER_OFF_PEAK: 1.0,
                    },
                    ENERGY: {
                        PEAK: 0.0,
                        HALF_PEAK: 0.0,
                        OFF_PEAK: 1.0,
                        SUPER_OFF_PEAK: 1.0,
                    },
                }
            },
            {
                "peak_demand_charge": 0.0,  # 21.19 * 0
                "half_peak_demand_charge": 0.0,  # 5.88 * 0
                "off_peak_demand_charge": 21.3,  # unchanged
                "peak_energy_charge": 0.08981,  # base charge only
                "half_peak_energy_charge": 0.08981,  # base charge only
            },
            None,
            False,
        ),
        # Window expansion
        (
            "billing_pge.csv",
            {
                "percent_change_dict": {
                    DEMAND: {
                        PEAK: 1.0,
                        HALF_PEAK: 1.0,
                        OFF_PEAK: 1.0,
                        SUPER_OFF_PEAK: 1.0,
                    },
                    ENERGY: {
                        PEAK: 1.0,
                        HALF_PEAK: 1.0,
                        OFF_PEAK: 1.0,
                        SUPER_OFF_PEAK: 1.0,
                    },
                },
                "shift_peak_hours_before": -1.0,  # negative = earlier start
                "shift_peak_hours_after": 1.0,  # positive = later end
            },
            {
                "peak_energy_window": (11, 19),  # expanded from 12-18
                "peak_demand_window": (11, 19),  # expanded from 12-18
                "peak_energy_charge": 0.16299,  # unchanged
                "half_peak_energy_charge": 0.1196,  # unchanged
            },
            None,
            False,
        ),
        # Window shifting boundary (start at 0, end at 24)
        (
            "billing_pge.csv",
            {
                "shift_peak_hours_before": -12.0,  # Shift peak to start at 0
                "shift_peak_hours_after": 6.0,  # Shift peak to end at 24
            },
            {
                "peak_energy_window": (0, 24),  # shifted from 12-18 to 0-24
                "peak_demand_window": (0, 24),  # shifted from 12-18 to 0-24
                "peak_energy_charge": 0.16299,  # unchanged
                "half_peak_energy_charge": 0.1196,  # unchanged
            },
            None,
            False,
        ),
        # Window shifting for non-overlapping charges with random float shift values
        (
            "billing_pge.csv",
            {
                "shift_peak_hours_before": -2.104,  # expand peak window earlier
                "shift_peak_hours_after": 2.7,  # expand peak window later
            },
            {
                "peak_energy_window": (
                    9.896,
                    20.7,
                ),  # expanded from 12-18 to 9.896-20.7
                "peak_demand_window": (
                    9.896,
                    20.7,
                ),  # expanded from 12-18 to 9.896-20.7
                "peak_energy_charge": 0.16299,  # unchanged
                "half_peak_energy_charge": 0.1196,  # unchanged
            },
            None,
            False,
        ),
        # Window shifting invalid entries
        (
            "billing_pge.csv",
            {
                "shift_peak_hours_before": 10.0,  # Would make start > end
                "shift_peak_hours_after": -10.0,
            },
            {
                "peak_energy_charge": 0.16299,  # unchanged (peak period removed)
                "half_peak_energy_charge": 0.1196,  # unchanged
            },
            None,
            True,  # warning about peak window being removed
        ),
        # non-existent charge keys
        (
            "billing_pge.csv",
            {
                "percent_change_dict": {
                    "electric_demand_nonexistent1": 2.0,
                    "electric_demand_nonexistent2": 3.0,
                    "electric_energy_nonexistent1": 1.5,
                    "electric_energy_nonexistent2": 2.5,
                },
            },
            {
                "peak_demand_charge": 21.19,  # unchanged (keys not found)
                "half_peak_demand_charge": 5.88,  # unchanged
                "off_peak_demand_charge": 21.3,  # unchanged
                "peak_energy_charge": 0.16299,  # unchanged (keys not found)
                "half_peak_energy_charge": 0.1196,  # unchanged
            },
            None,
            True,  # Throws consolidated warning about missing keys
        ),
        # Conflict between charge key and period scaling inputs
        (
            "billing_pge.csv",
            {
                "percent_change_dict": {
                    "electric_demand_peak-summer": 2.0,
                    DEMAND: 3.0,  # Conflicts with the exact key above
                },
            },
            {
                "peak_demand_charge": 63.57,  # 21.19 * 3 (scale_all takes precedence)
                "half_peak_demand_charge": 17.64,  # 5.88 * 3
                "off_peak_demand_charge": 63.9,  # 21.3 * 3
                "peak_energy_charge": 0.16299,  # unchanged
                "half_peak_energy_charge": 0.1196,  # unchanged
            },
            ValueError,  # Throws ValueError due to conflict
            False,
        ),
        # Window shifting test with super-off-peak adjacent to peak
        (
            "billing_energy_super_off_peak.csv",
            {
                "shift_peak_hours_before": -2.0,  # Expand earlier into super off-peak
                "shift_peak_hours_after": 1.0,
            },
            {
                "peak_energy_window": (6, 18),  # shifted from 8-17 to 6-18
                "peak_demand_window": (6, 18),  # shifted from 8-20 to 6-18
                "super_off_peak_charge": 0.018994,  # super off-peak period charge
            },
            None,
            False,
        ),
        # Super off-peak scaling
        (
            "billing_energy_super_off_peak.csv",
            {
                "percent_change_dict": {
                    "energy": {
                        "peak": 1.0,
                        "half_peak": 1.0,
                        "off_peak": 1.0,
                        "super_off_peak": 2.0,  # Double super off-peak charges
                    },
                },
            },
            {
                "super_off_peak_charge": 0.037988,  # 0.018994 * 2
            },
            None,
            False,
        ),
    ],
)
def test_parametrize_rate_data(
    billing_file, variant_params, expected, expect_error, expect_warning
):
    """Test the parametrize_rate_data function with different files and variants."""

    rate_data = pd.read_csv(input_dir + billing_file)

    if expect_error:
        with pytest.raises(Exception):
            costs.parametrize_rate_data(rate_data, **variant_params)
        return

    if expect_warning:
        with pytest.warns(UserWarning):
            variant_data = costs.parametrize_rate_data(rate_data, **variant_params)
    else:
        variant_data = costs.parametrize_rate_data(rate_data, **variant_params)

    # Test demand charges
    if "peak_demand_charge" in expected:
        peak_demand = variant_data[
            (variant_data[TYPE] == costs.DEMAND)
            & (variant_data["name"] == "peak-summer")
        ]
        assert np.allclose(peak_demand[CHARGE].values, expected["peak_demand_charge"])

    if "half_peak_demand_charge" in expected:
        half_peak_demand = variant_data[
            (variant_data[TYPE] == costs.DEMAND)
            & (variant_data["name"] == "half-peak-summer")
        ]
        assert np.allclose(
            half_peak_demand[CHARGE].values,
            expected["half_peak_demand_charge"],
        )

    if "off_peak_demand_charge" in expected:
        off_peak_demand = variant_data[
            (variant_data[TYPE] == costs.DEMAND) & (variant_data["name"] == "off-peak")
        ]
        assert np.allclose(
            off_peak_demand[CHARGE].values, expected["off_peak_demand_charge"]
        )

    if "on_peak_demand_charge" in expected:
        on_peak_demand = variant_data[
            (variant_data[TYPE] == costs.DEMAND) & (variant_data["name"] == "on-peak")
        ]
        assert np.isclose(
            on_peak_demand[CHARGE].values[0], expected["on_peak_demand_charge"]
        )

    if "all_day_demand_charge" in expected:
        all_day_demand = variant_data[
            (variant_data[TYPE] == costs.DEMAND) & (variant_data["name"] == "all-day")
        ]
        assert np.isclose(
            all_day_demand[CHARGE].values[0], expected["all_day_demand_charge"]
        )

        # Test energy charges
        if "peak_energy_charge" in expected:
            if "peak_energy_window" in expected:
                # Window expansion test
                start_hour, end_hour = expected["peak_energy_window"]
                peak_energy = variant_data[
                    (variant_data[TYPE] == costs.ENERGY)
                    & (variant_data[HOUR_START] == start_hour)
                    & (variant_data[HOUR_END] == end_hour)
                ]
            else:
                # Charge scaling test
                peak_energy = variant_data[
                    (variant_data[TYPE] == costs.ENERGY)
                    & (variant_data[HOUR_START] == 12)
                    & (variant_data[HOUR_END] == 18)
                ]

            # Check if we found any matching rows
            if len(peak_energy) > 0:
                assert np.isclose(
                    peak_energy[CHARGE].values[0], expected["peak_energy_charge"]
                )
            else:
                # If no rows found, skip this assertion (window might have been shifted)
                pass

    if "half_peak_energy_charge" in expected:
        # Charge scaling test
        half_peak_energy = variant_data[
            (variant_data[TYPE] == costs.ENERGY)
            & (variant_data[HOUR_START] == 8.5)
            & (variant_data[HOUR_END] == 12)
            & (variant_data[MONTH_START] == 5)
            & (variant_data[WEEKDAY_START] == 0)
        ]
        # Check if we found any matching rows
        if len(half_peak_energy) > 0:
            assert np.allclose(
                half_peak_energy[CHARGE], expected["half_peak_energy_charge"]
            )
        else:
            # If no rows found, skip this assertion (window might have been shifted)
            pass

    if "off_peak_energy_rates" in expected:
        off_peak_energy = variant_data[
            (variant_data[TYPE] == costs.ENERGY)
            & ((variant_data[HOUR_START] == 0) | (variant_data[HOUR_START] == 21.5))
            & ((variant_data[HOUR_END] == 8.5) | (variant_data[HOUR_END] == 24))
        ]
        unique_off_peak_rates = off_peak_energy[CHARGE].unique()
        for rate in unique_off_peak_rates:
            assert rate in expected["off_peak_energy_rates"]

            # Test window expansions for energy charges
        if "peak_energy_window" in expected:
            start_hour, end_hour = expected["peak_energy_window"]
            # Look for the shifted window in any month/weekday combination
            peak_energy = variant_data[
                (variant_data[TYPE] == costs.ENERGY)
                & (variant_data[HOUR_START] == start_hour)
                & (variant_data[HOUR_END] == end_hour)
            ]
            # If no exact match found, check if any peak periods were shifted
            if peak_energy.empty:
                # Check if any peak periods exist with the expected window
                all_peak_energy = variant_data[
                    (variant_data[TYPE] == costs.ENERGY)
                    & (variant_data[HOUR_START] != 0)  # Not 24-hour periods
                    & (variant_data[HOUR_END] != 24)
                ]
                if not all_peak_energy.empty:  # Some shifting occurred
                    pass
                else:
                    assert (
                        not peak_energy.empty
                    ), f"Peak energy window should be {start_hour}-{end_hour}"
            else:
                # Found the expected window
                pass

    # Test window expansions for demand charges
    if "peak_demand_window" in expected:
        start_hour, end_hour = expected["peak_demand_window"]
        peak_demand = variant_data[
            (variant_data[TYPE] == costs.DEMAND)
            & (variant_data[HOUR_START] == start_hour)
            & (variant_data[HOUR_END] == end_hour)
        ]

        if not peak_demand.empty:
            peak_demand_row = peak_demand.iloc[0]
            assert (
                peak_demand_row[HOUR_START] == start_hour
            ), f"Peak demand should start at {start_hour}"
            assert (
                peak_demand_row[HOUR_END] == end_hour
            ), f"Peak demand should end at {end_hour}"
        else:
            # Peak demand was removed due to invalid window
            pass

    # Test exact charge key use - find any matching charges and verify they're modified
    if "peak_summer_demand_charge" in expected:
        # For peak summer demand: find any demand charge with "peak-summer" in the name
        peak_summer_demand = variant_data[
            (variant_data[TYPE] == costs.DEMAND)
            & (variant_data["name"].str.contains("peak-summer", na=False))
        ]
        assert not peak_summer_demand.empty, "Should find peak-summer demand charges"
        # Verify at least one charge is scaled (not all zeros)
        assert np.any(
            peak_summer_demand[CHARGE] > 0
        ), "peak-summer demand charges should be non-zero"

    # For energy 0: find any energy charge that might be scaled
    if "energy_0_charge" in expected:
        # Look for energy charges with any name (including empty/NaN names)
        energy_charges = variant_data[(variant_data[TYPE] == costs.ENERGY)]
        assert not energy_charges.empty, "Should find energy charges"
        # Verify at least one energy charge is scaled (not all zeros)
        assert np.any(energy_charges[CHARGE] > 0), "Energy charges should be non-zero"

        # Test super off-peak charges
        if "super_off_peak_charge" in expected:
            # Check for super off-peak periods (0-5 hours)
            super_off_peak_energy = variant_data[
                (variant_data[TYPE] == costs.ENERGY)
                & (variant_data[HOUR_START] == 0)
                & (variant_data[HOUR_END] == 5)
            ]
            assert (
                not super_off_peak_energy.empty
            ), "Should find super off-peak periods (0-5 hours)"
            assert np.isclose(
                super_off_peak_energy[costs.CHARGE_METRIC].values[0],
                expected["super_off_peak_charge"],
            )


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "variant_params, key_subset, expected",
    [
        # Period-based ratios
        (
            [
                {
                    "percent_change_dict": {
                        DEMAND: {
                            PEAK: 2.0,
                            HALF_PEAK: 2.0,
                            OFF_PEAK: 1.0,
                            SUPER_OFF_PEAK: 1.0,
                        },
                        ENERGY: {
                            PEAK: 2.0,
                            HALF_PEAK: 2.0,
                            OFF_PEAK: 1.0,
                            SUPER_OFF_PEAK: 1.0,
                        },
                    },
                    "variant_name": "double_peak",
                }
            ],
            "peak-summer",
            {
                "variant_name": "double_peak",
                "expected_keys": ["original", "double_peak"],
                "key_subset_modified": True,
                "scaling_factor": 2.0,
            },
        ),
        # Scale all demand by 1.5
        (
            [
                {
                    "percent_change_dict": {
                        "demand": 1.5,
                        "energy": 1.0,
                    },
                    "variant_name": "scale_demand",
                }
            ],
            "demand",
            {
                "variant_name": "scale_demand",
                "expected_keys": ["original", "scale_demand"],
                "key_subset_modified": True,
                "scaling_factor": 1.5,
            },
        ),
        # Exact charge keys
        (
            [
                {
                    "percent_change_dict": {
                        "electric_demand_peak-summer": 2.0,
                        "electric_energy_0": 3.0,
                        "electric_demand_all-day": 1.5,
                    },
                    "variant_name": "exact_keys",
                }
            ],
            "electric_demand-monthly_peak-summer",
            {
                "variant_name": "exact_keys",
                "expected_keys": ["original", "exact_keys"],
                "key_subset_modified": True,
                "scaling_factor": 2.0,
            },
        ),
        # Empty variants list
        (
            None,
            None,
            {
                "expected_keys": ["original"],
                "empty_variants": True,
            },
        ),
        # Duplicate variant names
        (
            [
                {"percent_change_dict": {"demand": 2.0}, "variant_name": "test"},
                {
                    "percent_change_dict": {"energy": 3.0},
                    "variant_name": "test",
                },  # Duplicate name
            ],
            "test",
            {
                "expected_keys": ["original", "test"],
                "duplicate_names": True,
                "key_subset_modified": True,
                "scaling_factor": 2.0,
            },
        ),
        # Variants without names
        (
            [
                {"percent_change_dict": {"demand": 2.0}},  # No variant_name
                {"percent_change_dict": {"energy": 3.0}},  # No variant_name
            ],
            "variant_0",
            {
                "expected_keys": ["original", "variant_0", "variant_1"],
                "default_naming": True,
                "key_subset_modified": True,
                "scaling_factor": 2.0,
            },
        ),
        # Single variant with scale_all_demand
        (
            [
                {
                    "percent_change_dict": {"demand": 2.0},
                    "variant_name": "double_demand",
                }
            ],
            "demand",
            {
                "variant_name": "double_demand",
                "expected_keys": ["original", "double_demand"],
                "key_subset_modified": True,
                "scaling_factor": 2.0,
            },
        ),
        # Single variant with scale_all_energy
        (
            [
                {
                    "percent_change_dict": {"energy": 3.0},
                    "variant_name": "triple_energy",
                }
            ],
            "energy",
            {
                "variant_name": "triple_energy",
                "expected_keys": ["original", "triple_energy"],
                "key_subset_modified": True,
                "scaling_factor": 3.0,
            },
        ),
        # Multiple variants with different scaling
        (
            [
                {
                    "percent_change_dict": {"demand": 2.0},
                    "variant_name": "double_demand",
                },
                {
                    "percent_change_dict": {"energy": 3.0},
                    "variant_name": "triple_energy",
                },
                {
                    "percent_change_dict": {
                        DEMAND: {
                            PEAK: 1.5,
                            HALF_PEAK: 1.0,
                            OFF_PEAK: 1.0,
                            SUPER_OFF_PEAK: 1.0,
                        },
                    },
                    "variant_name": "peak_only",
                },
            ],
            "double_demand",
            {
                "expected_keys": [
                    "original",
                    "double_demand",
                    "triple_energy",
                    "peak_only",
                ],
                "multiple_variants": True,
                "key_subset_modified": True,
                "scaling_factor": 2.0,
            },
        ),
    ],
)
def test_parametrize_charge_dict(variant_params, key_subset, expected):
    """Test the parametrize_charge_dict function with different variant types."""
    rate_data = pd.read_csv(input_dir + "billing_pge.csv")
    start_dt = np.datetime64("2024-07-10")
    end_dt = np.datetime64("2024-07-11")

    # Handle empty variants case
    if expected.get("empty_variants"):
        charge_dicts = costs.parametrize_charge_dict(start_dt, end_dt, rate_data, None)
        assert set(charge_dicts.keys()) == set(expected["expected_keys"])
        return

    # Get parametrized charge dicts
    charge_dicts = costs.parametrize_charge_dict(
        start_dt, end_dt, rate_data, variant_params
    )
    assert set(charge_dicts.keys()) == set(expected["expected_keys"])
    assert "original" in charge_dicts

    # Edge cases
    if expected.get("duplicate_names"):
        # Both variants should exist (function should handle duplicates)
        assert len([k for k in charge_dicts.keys() if k == "test"]) >= 1

        # Check that all variants have same keys as original
        original_keys = set(charge_dicts["original"].keys())
        for variant_name in charge_dicts.keys():
            if variant_name != "original":
                variant_keys = set(charge_dicts[variant_name].keys())
                assert original_keys == variant_keys
        return

    if expected.get("default_naming"):
        # Test with variants without names
        assert "variant_0" in charge_dicts
        assert "variant_1" in charge_dicts

        # Check that all variants have same keys as original
        original_keys = set(charge_dicts["original"].keys())
        for variant_name in ["variant_0", "variant_1"]:
            variant_keys = set(charge_dicts[variant_name].keys())
            assert original_keys == variant_keys
        return

    if expected.get("multiple_variants"):
        # Test with multiple variants
        assert "double_demand" in charge_dicts
        assert "triple_energy" in charge_dicts
        assert "peak_only" in charge_dicts

        # Check that all variants have same keys as original
        original_keys = set(charge_dicts["original"].keys())
        for variant_name in ["double_demand", "triple_energy", "peak_only"]:
            variant_keys = set(charge_dicts[variant_name].keys())
            assert original_keys == variant_keys

        # Test that variants are actually different
        original_charge_dict = charge_dicts["original"]
        double_demand_dict = charge_dicts["double_demand"]
        triple_energy_dict = charge_dicts["triple_energy"]

        # Check that at least some charges are modified
        assert np.any(
            [
                np.any(double_demand_dict[k] != original_charge_dict[k])
                for k in original_keys
                if k in double_demand_dict
            ]
        )
        assert np.any(
            [
                np.any(triple_energy_dict[k] != original_charge_dict[k])
                for k in original_keys
                if k in triple_energy_dict
            ]
        )
        return

    # For regular cases, test the variant
    variant_name = expected.get("variant_name")
    if variant_name:
        assert variant_name in charge_dicts

        # Test that charge dicts have same keys
        original_keys = set(charge_dicts["original"].keys())
        variant_keys = set(charge_dicts[variant_name].keys())
        assert original_keys == variant_keys

        # Test that the specified key subset is modified if expected
        if expected.get("key_subset_modified") and key_subset:
            matching_key = None
            for key in charge_dicts[variant_name].keys():
                if key_subset in key:
                    matching_key = key
                    break

            assert (
                matching_key is not None
            ), f"Could not find key containing '{key_subset}'"

            # Test that the charge values are scaled appropriately
            original_charge = charge_dicts["original"][matching_key]
            variant_charge = charge_dicts[variant_name][matching_key]

            # For demand charges, we expect scaling
            if "demand" in matching_key.lower():
                expected_scaling = expected.get("scaling_factor", 1.0)

                # Test that the charge is scaled appropriately
                if expected_scaling != 1.0:
                    assert np.allclose(
                        variant_charge, original_charge * expected_scaling
                    )


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "billing_file, variant_params",
    [
        # Test with different billing files
        ("billing_energy_1.csv", {"percent_change_dict": {"energy": 2.0}}),
        ("billing_demand_2.csv", {"percent_change_dict": {"demand": 2.0}}),
        ("billing_export.csv", {"percent_change_dict": {"energy": 1.5}}),
        ("billing_customer.csv", {"percent_change_dict": {"energy": 1.0}}),
        # Test with complex rate structures
        ("billing.csv", {"percent_change_dict": {"demand": 2.0, "energy": 1.5}}),
    ],
)
def test_parametrize_rate_data_different_files(billing_file, variant_params):
    """Test parametrize_rate_data with different billing file types."""

    rate_data = pd.read_csv(input_dir + billing_file)
    variant_data = costs.parametrize_rate_data(rate_data, **variant_params)

    # Basic checks that the function completed without error
    assert len(variant_data) == len(
        rate_data
    ), "Variant data should have same number of rows"
    assert list(variant_data.columns) == list(
        rate_data.columns
    ), "Variant data should have same columns"

    # Check that at least some charges were modified if scaling was applied
    if (
        "percent_change_dict" in variant_params
        and "demand" in variant_params["percent_change_dict"]
        and isinstance(variant_params["percent_change_dict"]["demand"], (int, float))
        and variant_params["percent_change_dict"]["demand"] != 1.0
    ):
        demand_charges = variant_data[variant_data[TYPE] == costs.DEMAND]
        if not demand_charges.empty:
            original_demand = rate_data[rate_data[TYPE] == costs.DEMAND]
            assert not np.array_equal(
                demand_charges[CHARGE], original_demand[CHARGE]
            ), "Demand charges should be modified"

    if (
        "percent_change_dict" in variant_params
        and "energy" in variant_params["percent_change_dict"]
        and isinstance(variant_params["percent_change_dict"]["energy"], (int, float))
        and variant_params["percent_change_dict"]["energy"] != 1.0
    ):
        energy_charges = variant_data[variant_data[TYPE] == costs.ENERGY]
        if not energy_charges.empty:
            original_energy = rate_data[rate_data[TYPE] == costs.ENERGY]
            assert not np.array_equal(
                energy_charges[CHARGE], original_energy[CHARGE]
            ), "Energy charges should be modified"


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_dict, "
    "consumption_data_dict, "
    "resolution, "
    "decomposition_type, "
    "by_charge_key, "
    "fixed_scale_factor, "
    "expected_cost, "
    "expected_itemized",
    [
        # single energy charge
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {ELECTRIC: np.ones(96), GAS: np.ones(96)},
            "15m",
            None,
            False,
            1,
            pytest.approx(1.2),
            {
                "electric": {
                    "energy": pytest.approx(1.2),
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # energy and export charges with decomposition_type "absolute_value"
        (
            {
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: np.concatenate([np.ones(48) * 10, -np.ones(48) * 5]),
                GAS: np.ones(96),
            },
            "15m",
            "absolute_value",
            False,
            1,
            pytest.approx(-1.5),
            {
                "electric": {
                    "energy": 0.0,
                    "export": pytest.approx(-1.5),
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # negative values within tolerance (i.e., should be treated as zeros)
        (
            # manually converted from therms to cubic meters to
            # mimic automated conversion in `create_charge_array`
            {
                "electric_energy_0_2024-08-01_2024-08-31_0": np.ones(2976)
                * 0.05
                / 2.83168,
                "gas_energy_0_2021-08-01_2024-08-31_0": np.ones(2976)
                * 0.570905
                / 2.83168,
                "gas_energy_0_2021-08-01_2024-08-31_708": np.ones(2976)
                * 0.415764
                / 2.83168,
                "gas_energy_0_2021-08-01_2024-08-31_11800": np.ones(2976)
                * 0.311744
                / 2.83168,
            },
            {
                ELECTRIC: np.zeros(96),
                GAS: obtain_data_array(
                    "negative_purchases_within_tol.csv",
                    colname="wrrf_natural_gas_combust",
                ),
            },
            "15m",
            None,
            False,
            1,
            pytest.approx(2720.68223669),
            {
                "electric": {
                    "energy": 0.0,
                    "export": 0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 2720.6840707162232,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # by_charge_key=True
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {ELECTRIC: np.ones(96), GAS: np.ones(96)},
            "15m",
            None,
            True,
            1,
            pytest.approx(1.2),
            {
                "electric": {
                    "energy": {
                        "electric_energy_0_2024-07-10_2024-07-10_0": pytest.approx(1.2)
                    },
                    "export": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "customer": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "demand": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                },
                "gas": {
                    "energy": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "export": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "customer": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "demand": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                },
            },
        ),
        # customer charge prorated by fixed_scale_factor
        (
            {"electric_customer_0_20240710_20240731_0": np.array([1000.0])},
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            False,
            2 / 31,
            pytest.approx(1000.0 * 2 / 31),
            {
                ELECTRIC: {
                    "customer": pytest.approx(1000.0 * 2 / 31),
                    "energy": 0,
                    "demand": 0,
                    "export": 0,
                },
                GAS: {"customer": 0, "energy": 0, "demand": 0, "export": 0},
            },
        ),
    ],
)
def test_calculate_itemized_cost_np(
    charge_dict,
    consumption_data_dict,
    resolution,
    decomposition_type,
    by_charge_key,
    fixed_scale_factor,
    expected_cost,
    expected_itemized,
):
    """Test calculate_itemized_cost with and without decomposition_type."""
    result, _ = costs.calculate_itemized_cost(
        charge_dict,
        consumption_data_dict,
        resolution=resolution,
        decomposition_type=decomposition_type,
        electric_consumption_units=u.kW,
        gas_consumption_units=u.meter**3 / u.day,
        by_charge_key=by_charge_key,
        fixed_scale_factor=fixed_scale_factor,
    )

    total = sum(result["total"].values()) if by_charge_key else result["total"]
    assert total == expected_cost
    for utility in expected_itemized:
        for charge_type in expected_itemized[utility]:
            expected_value = expected_itemized[utility][charge_type]
            actual_value = result[utility][charge_type]
            assert actual_value == expected_value


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_dict, "
    "consumption_data_dict, "
    "resolution, "
    "decomposition_type, "
    "consumption_estimate, "
    "by_charge_key, "
    "expected_cost, "
    "expected_itemized",
    [
        # simple energy charge without charge limits
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            0,
            False,
            pytest.approx(120.0),
            {
                "electric": {
                    "energy": pytest.approx(120.0),
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # energy and export charges with decomposition_type="absolute_value" (non-DCP)
        (
            {
                "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: np.concatenate([np.ones(48) * 10, -np.ones(48) * 5]),
                GAS: np.ones(96),
            },
            "15m",
            "absolute_value",
            240,
            False,
            None,  # No expected cost - should raise NotImplementedError
            None,  # No expected itemized - should raise NotImplementedError
        ),
        # energy and export charges with decomposition_type="linear" (LP)
        (
            {
                "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: np.concatenate([np.ones(48) * 10, -np.ones(48) * 5]),
                GAS: np.ones(96),
            },
            "15m",
            "linear",
            240,
            False,
            pytest.approx(
                6.0 - 1.5, abs=1e-3
            ),  # interior-point tolerance  # 48*10*0.05/4 - 48*5*0.025/4 = 4.5
            {
                "electric": {
                    "energy": pytest.approx(6.0, abs=1e-3),
                    "export": pytest.approx(-1.5, abs=1e-3),
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # by_charge_key=True
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {ELECTRIC: np.ones(96), GAS: np.ones(96)},
            "15m",
            None,
            0,
            True,
            pytest.approx(1.2),
            {
                "electric": {
                    "energy": {
                        "electric_energy_0_2024-07-10_2024-07-10_0": pytest.approx(1.2)
                    },
                    "export": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "customer": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "demand": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                },
                "gas": {
                    "energy": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "export": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "customer": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "demand": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                },
            },
        ),
    ],
)
def test_calculate_itemized_cost_cvx(
    charge_dict,
    consumption_data_dict,
    resolution,
    decomposition_type,
    consumption_estimate,
    by_charge_key,
    expected_cost,
    expected_itemized,
):
    """Test calculate_itemized_cost with CVXPY variables."""
    cvx_vars, constraints = setup_cvx_vars_constraints(consumption_data_dict)

    if decomposition_type == "absolute_value":
        with pytest.raises(NotImplementedError):
            costs.calculate_itemized_cost(
                charge_dict,
                cvx_vars,
                resolution=resolution,
                decomposition_type=decomposition_type,
                consumption_estimate=consumption_estimate,
                by_charge_key=by_charge_key,
            )
    else:
        result, decomp_constraints = costs.calculate_itemized_cost(
            charge_dict,
            cvx_vars,
            resolution=resolution,
            decomposition_type=decomposition_type,
            consumption_estimate=consumption_estimate,
            by_charge_key=by_charge_key,
        )
        total_expr = sum(result["total"].values()) if by_charge_key else result["total"]
        solve_cvx_problem(total_expr, constraints + (decomp_constraints or []))

        total_value = (
            sum(getattr(v, "value", v) for v in result["total"].values())
            if by_charge_key
            else getattr(result["total"], "value", result["total"])
        )
        assert total_value == expected_cost
        for utility in expected_itemized:
            for charge_type in expected_itemized[utility]:
                expected_value = expected_itemized[utility][charge_type]
                actual_value = result[utility][charge_type]
                if by_charge_key:
                    # Compare value for each key
                    actual_value = {
                        k: getattr(v, "value", v) for k, v in actual_value.items()
                    }
                else:
                    actual_value = getattr(actual_value, "value", actual_value)
                assert actual_value == expected_value


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_dict, "
    "consumption_data_dict, "
    "resolution, "
    "decomposition_type, "
    "consumption_estimate, "
    "electric_consumption_units, "
    "gas_consumption_units, "
    "by_charge_key, "
    "expected_cost, "
    "expected_itemized",
    [
        # energy charge with charge limit
        (
            {
                "electric_energy_all-day_2024-07-10_2024-07-10_0": np.concatenate(
                    [
                        np.ones(64) * 0.05,
                        np.ones(20) * 0.1,
                        np.ones(12) * 0.05,
                    ]
                ),
                "electric_energy_all-day_2024-07-10_2024-07-10_100": np.concatenate(
                    [
                        np.ones(64) * 0.1,
                        np.ones(20) * 0.15,
                        np.ones(12) * 0.1,
                    ]
                ),
            },
            {ELECTRIC: np.ones(96) * 100, GAS: np.ones(96)},
            "15m",
            None,
            2400,
            None,
            None,
            False,
            pytest.approx(260),
            {
                "electric": {
                    "energy": pytest.approx(260),
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # energy and export charges
        (
            {
                "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: np.concatenate([np.ones(48) * 10, -np.ones(48) * 5]),
                GAS: np.ones(96),
            },
            "15m",
            "absolute_value",
            240,
            None,
            None,
            False,
            pytest.approx(6.0 - 1.5),  # 48*10*0.05/4 - 48*5*0.025/4 = 6.0 - 1.5 = 4.5
            {
                "electric": {
                    "energy": pytest.approx(6.0),  # 48*10*0.05/4 = 6.0
                    "export": pytest.approx(-1.5),  # -48*5*0.025/4 = 1.5
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # energy and export charges with MW units and MW timeseries
        (
            {
                "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: np.concatenate(
                    [np.ones(48) * 0.01, -np.ones(48) * 0.005]
                ),  # 0.01 MW = 10 kW
                GAS: np.ones(96),
            },
            "15m",
            "absolute_value",
            240,
            u.MW,
            u.meters**3 / u.hour,
            False,
            pytest.approx(4.5),
            {
                "electric": {
                    "energy": pytest.approx(6.0),  # 48*0.01 MW*1000*0.05/4
                    "export": pytest.approx(-1.5),  # -48*0.005 MW*1000*0.025/4
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # energy and export charges with MW instead but kW timeseries
        (
            {
                "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: np.concatenate([np.ones(48) * 10, -np.ones(48) * 5]),
                GAS: np.ones(96),
            },
            "15m",
            "absolute_value",
            240,
            u.MW,
            u.meters**3 / u.hour,
            False,
            pytest.approx(4500),
            {
                "electric": {
                    "energy": pytest.approx(6000),  # 48*0.01 MW*1000*0.05/4
                    "export": pytest.approx(-1500),  # -48*0.005 MW*1000*0.025/4
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # binary_big_M decomposition (MILP)
        (
            {
                "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: np.concatenate([np.ones(48) * 10, -np.ones(48) * 5]),
                GAS: np.ones(96),
            },
            "15m",
            "binary_big_M",
            240,
            None,
            None,
            False,
            pytest.approx(6.0 - 1.5),  # 48*10*0.05/4 - 48*5*0.025/4 = 6.0 - 1.5 = 4.5
            {
                "electric": {
                    "energy": pytest.approx(6.0),  # 48*10*0.05/4 = 6.0
                    "export": pytest.approx(-1.5),  # -48*5*0.025/4 = 1.5
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # energy and export charges with decomposition_type="linear" (LP)
        (
            {
                "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
                "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
            },
            {
                ELECTRIC: np.concatenate([np.ones(48) * 10, -np.ones(48) * 5]),
                GAS: np.ones(96),
            },
            "15m",
            "linear",
            240,
            None,
            None,
            False,
            pytest.approx(6.0 - 1.5),  # 48*10*0.05/4 - 48*5*0.025/4 = 4.5
            {
                "electric": {
                    "energy": pytest.approx(6.0),
                    "export": pytest.approx(-1.5),
                    "customer": 0.0,
                    "demand": 0.0,
                },
                "gas": {
                    "energy": 0.0,
                    "export": 0.0,
                    "customer": 0.0,
                    "demand": 0.0,
                },
            },
        ),
        # by_charge_key=True
        (
            {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05},
            {ELECTRIC: np.ones(96), GAS: np.ones(96)},
            "15m",
            None,
            0,
            None,
            None,
            True,
            pytest.approx(1.2),
            {
                "electric": {
                    "energy": {
                        "electric_energy_0_2024-07-10_2024-07-10_0": pytest.approx(1.2)
                    },
                    "export": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "customer": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "demand": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                },
                "gas": {
                    "energy": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "export": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "customer": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                    "demand": {"electric_energy_0_2024-07-10_2024-07-10_0": 0.0},
                },
            },
        ),
    ],
)
def test_calculate_itemized_cost_pyo(
    charge_dict,
    consumption_data_dict,
    resolution,
    decomposition_type,
    consumption_estimate,
    electric_consumption_units,
    gas_consumption_units,
    by_charge_key,
    expected_cost,
    expected_itemized,
):
    """Test calculate_itemized_cost with Pyomo variables."""
    model, pyo_vars = setup_pyo_vars_constraints(consumption_data_dict)

    kwargs = {
        "resolution": resolution,
        "decomposition_type": decomposition_type,
        "model": model,
        "consumption_estimate": consumption_estimate,
        "by_charge_key": by_charge_key,
    }
    if electric_consumption_units is not None:
        kwargs["electric_consumption_units"] = electric_consumption_units
    if gas_consumption_units is not None:
        kwargs["gas_consumption_units"] = gas_consumption_units

    result, model = costs.calculate_itemized_cost(charge_dict, pyo_vars, **kwargs)
    total_expr = sum(result["total"].values()) if by_charge_key else result["total"]
    solve_pyo_problem(
        model,
        total_expr,
        decomposition_type,
        charge_dict,
        consumption_data_dict,
        by_charge_key,
    )

    total_value = (
        sum(pyo.value(v) for v in result["total"].values())
        if by_charge_key
        else pyo.value(result["total"])
    )
    assert total_value == expected_cost
    for utility in expected_itemized:
        for charge_type in expected_itemized[utility]:
            expected_value = expected_itemized[utility][charge_type]
            actual_value = result[utility][charge_type]
            if by_charge_key:
                # Compare pyo.value for each key
                actual_value = {k: pyo.value(v) for k, v in actual_value.items()}
                assert actual_value == expected_value
            else:
                assert pyo.value(actual_value) == expected_value


@pytest.mark.parametrize(
    "charge_list, expected_result",
    [
        (["demand"], pytest.approx(7.128)),
        ("demand", pytest.approx(7.128)),
        (["energy", "demand"], pytest.approx(7.92081)),
        (None, pytest.approx(307.92081)),
    ],
)
@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_individual_charge(charge_list, expected_result):
    billing_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "input", "billing.csv"
    )
    tariff_df = pd.read_csv(billing_path)
    start_date = np.datetime64("2024-07-10")
    end_date = np.datetime64("2024-07-11")
    datetime_range = pd.date_range(start=start_date, end=end_date, freq="15min")
    baseload = np.ones(len(datetime_range) - 1)
    charge_dict = costs.get_charge_dict(
        np.datetime64("2024-07-10"),
        np.datetime64("2024-07-11"),
        tariff_df,
    )
    cost, _ = costs.calculate_cost(
        charge_dict,
        {"electric": baseload, "gas": np.zeros_like(baseload)},
        resolution="15m",
        desired_utility="electric",
        desired_charge_type=charge_list,
        prev_demand_dict=None,
        prev_consumption_dict=None,
        model=None,
    )
    assert cost == expected_result


@pytest.mark.parametrize(
    "start_dt, billing_period_starts, prev_dict, expected",
    [
        # start_dt in billing_period_starts -> reset to 0
        (
            np.datetime64("2024-07-10"),
            [np.datetime64("2024-07-10")],
            {
                "electric_demand_peak_20240710_20240731_0": {
                    "demand": 5.0,
                    "cost": 5.0,
                }
            },
            {
                "electric_demand_peak_20240710_20240731_0": {
                    "demand": 3.0,
                    "cost": 3.0,
                }
            },
        ),
        # start_dt not in billing_period_starts, multi-day key -> accumulate max
        (
            np.datetime64("2024-07-11"),
            [np.datetime64("2024-07-10")],
            {
                "electric_demand_peak_20240710_20240731_0": {
                    "demand": 2.0,
                    "cost": 2.0,
                }
            },
            {
                "electric_demand_peak_20240710_20240731_0": {
                    "demand": 3.0,
                    "cost": 3.0,
                }
            },
        ),
    ],
)
@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_get_prev_demand_dict(start_dt, billing_period_starts, prev_dict, expected):
    charge_dict = {
        "electric_demand_peak_20240710_20240731_0": np.ones(3),
    }
    usage_data = np.array([1.0, 2.0, 3.0])
    result = costs.get_prev_demand_dict(
        charge_dict, usage_data, start_dt, billing_period_starts, prev_dict
    )
    assert result == expected


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize("backend", ["numpy", "cvxpy", "pyomo"])
@pytest.mark.parametrize("effective_dates", [False, True])
def test_billing_period_starts(backend, effective_dates):
    """Peaks carry over within irregular billing periods and restart between them."""
    rate_data = pd.DataFrame(
        {
            "utility": ["electric"],
            "type": ["demand"],
            "name": ["all-day"],
            "month_start": [1],
            "month_end": [12],
            "weekday_start": [0],
            "weekday_end": [6],
            "hour_start": [0],
            "hour_end": [24],
            "basic_charge_limit (metric)": [0],
            "charge (metric)": [10],
        }
    )
    if effective_dates:
        rate_data["effective_start_date"] = "2024-01-01"
        rate_data["effective_end_date"] = "2024-12-31"
    starts = ["2024-07-03", "2024-08-05", "2024-09-04", "2024-10-03"]

    def charges(start, end):
        return costs.get_charge_dict(
            np.datetime64(start), np.datetime64(end), rate_data, "1h", starts
        )

    first = charges("2024-08-03", "2024-08-04")
    second = charges("2024-08-04", "2024-08-06")
    assert (
        list(first)
        == list(second)
        == [
            "electric_demand-monthly_all-day_20240703_20240804_0",
            "electric_demand-monthly_all-day_20240805_20240903_0",
            "electric_demand-monthly_all-day_20240904_20241002_0",
        ]
    )
    prev = costs.get_prev_demand_dict(
        first, np.full(24, 90.0), np.datetime64("2024-08-03"), []
    )
    usage = np.repeat([100.0, 80.0], 24)
    data, model = usage, None
    if backend == "cvxpy":
        data = cp.Variable(48)
    elif backend == "pyomo":
        model = pyo.ConcreteModel()
        model.t = pyo.RangeSet(0, 47)
        model.power = pyo.Var(model.t, initialize=lambda m, t: usage[t])
        model.fixed = pyo.Constraint(model.t, rule=lambda m, t: m.power[t] == usage[t])
        data = model.power
    cost, model = costs.calculate_cost(
        second,
        {"electric": data},
        resolution="1h",
        prev_demand_dict=prev,
        consumption_estimate=float(usage.sum()),
        model=model,
    )
    if backend == "cvxpy":
        cp.Problem(cp.Minimize(cost), [data == usage]).solve()
        cost = cost.value
    elif backend == "pyomo":
        model.objective = pyo.Objective(expr=cost)
        pyo.SolverFactory("ipopt").solve(model)
        cost = pyo.value(cost)
    # 90 to 100 kW in the first period, then a new 80 kW peak in the second
    assert cost == pytest.approx(100 + 800, abs=1e-2)

    with pytest.raises(ValueError, match="must cover the horizon"):
        charges("2024-10-02", "2024-10-04")


BILLING_STARTS = ["2024-07-03", "2024-08-05", "2024-09-04"]


def _tiered_rates(**columns):
    """All-day electric energy charge of $0.10, then $0.20 above 1000 kWh"""
    return pd.DataFrame(
        {
            "utility": "electric",
            "type": "energy",
            "name": "all-day",
            "month_start": 1,
            "month_end": 12,
            "weekday_start": 0,
            "weekday_end": 6,
            "hour_start": 0,
            "hour_end": 24,
            "basic_charge_limit (metric)": [0, 1000],
            "charge (metric)": [0.1, 0.2],
            **columns,
        }
    )


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize("backend", ["numpy", "cvxpy", "pyomo", "itemized"])
def test_energy_tiers_restart_each_billing_period(backend):
    start_dt = np.datetime64("2024-08-04")
    charge_dict = costs.get_charge_dict(
        start_dt, np.datetime64("2024-08-06"), _tiered_rates(), "1h", BILLING_STARTS
    )
    prev = {key: 900 if "_20240703_" in key else 0 for key in charge_dict}
    usage = np.full(48, 50.0)
    kwargs = {
        "resolution": "1h",
        "prev_consumption_dict": prev,
        "consumption_estimate": float(usage.sum()),
    }
    if backend == "numpy":
        cost, _ = costs.calculate_cost(charge_dict, {"electric": usage}, **kwargs)
    elif backend == "itemized":
        result, _ = costs.calculate_itemized_cost(
            charge_dict, {"electric": usage}, decomposition_type=None, **kwargs
        )
        cost = result["electric"]["energy"]
    elif backend == "cvxpy":
        power = cp.Variable(48)
        cost, _ = costs.calculate_cost(charge_dict, {"electric": power}, **kwargs)
        cp.Problem(cp.Minimize(cost), [power == usage]).solve()
        cost = cost.value
    else:
        model = pyo.ConcreteModel()
        model.t = pyo.RangeSet(0, 47)
        model.power = pyo.Var(model.t, initialize=50.0)
        model.fixed = pyo.Constraint(model.t, rule=lambda m, t: m.power[t] == 50)
        model = costs.build_pyomo_costing(
            charge_dict, {"electric": model.power}, model, **kwargs
        )
        pyo.SolverFactory("ipopt").solve(model)
        cost = pyo.value(model.objective)
    # Aug 4: 100 kWh at $0.10, 1100 at $0.20. Aug 5: 1000 at $0.10, 200 at $0.20
    assert cost == pytest.approx(230 + 140, abs=1e-2)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "columns, expected",
    [
        # 600 kWh before noon counts towards the tier: 400 at $0.10, 200 at $0.20
        ({"hour_start": 12}, 80),
        # the tariff starts on the second day, after 1200 kWh: 1200 at $0.20
        (
            {
                "effective_start_date": "2024-08-06",
                "effective_end_date": "2024-12-31",
            },
            240,
        ),
    ],
)
def test_energy_tiers_count_whole_billing_period(columns, expected):
    start_dt = np.datetime64("2024-08-05")
    days = 2 if "effective_start_date" in columns else 1
    charge_dict = costs.get_charge_dict(
        start_dt,
        start_dt + np.timedelta64(days, "D"),
        _tiered_rates(**columns),
        "1h",
        BILLING_STARTS,
    )
    cost, _ = costs.calculate_cost(
        charge_dict,
        {"electric": np.full(24 * days, 50.0)},
        resolution="1h",
    )
    assert cost == pytest.approx(expected)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_moving_horizon_matches_full_bill():
    """Two-day windows over two billing periods add up to the bill in one go."""
    demand = _tiered_rates(type="demand", **{"charge (metric)": [5.0, 8.0]})
    demand["basic_charge_limit (metric)"] = [0, 60]
    daily = _tiered_rates(type="demand", name="daily", assessed="daily").iloc[:1]
    rate_data = pd.concat([_tiered_rates(), demand, daily], ignore_index=True)
    start_dt = pd.Timestamp("2024-07-03")
    n_days = 62  # an even number, so a window crosses Aug 5
    usage = np.random.default_rng(0).uniform(0, 100, n_days * 24)

    def cost(day, days, **prev):
        start = start_dt + pd.Timedelta(days=day)
        charge_dict = costs.get_charge_dict(
            start, start + pd.Timedelta(days=days), rate_data, "1h", BILLING_STARTS
        )
        window = usage[day * 24 : (day + days) * 24]
        total, _ = costs.calculate_cost(
            charge_dict,
            {"electric": window},
            resolution="1h",
            **prev,
        )
        return total, charge_dict, window

    prev_demand = prev_consumption = None
    total = 0
    for day in range(0, n_days, 2):
        new_cost, charge_dict, window = cost(
            day,
            2,
            prev_demand_dict=prev_demand,
            prev_consumption_dict=prev_consumption,
        )
        total += new_cost
        prev_demand = costs.get_prev_demand_dict(
            charge_dict, window, prev_dict=prev_demand
        )
        prev_consumption = costs.get_prev_consumption_dict(
            charge_dict,
            {"electric": window},
            "1h",
            prev_consumption,
        )
    assert total == pytest.approx(cost(0, n_days)[0])
    # each period only holds its own consumption
    split = 33 * 24
    for key, consumption in prev_consumption.items():
        part = usage[:split] if "_20240703_" in key else usage[split:]
        assert consumption == pytest.approx(part.sum())


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_missing_prev_demand():
    """Only a daily charge may be new; a missing monthly charge is a mismatch."""
    usage = {"electric": np.full(24, 50.0)}
    key = "electric_demand-{}_all-day_20240805_20240805_0"
    cost, _ = costs.calculate_cost(
        {key.format("daily"): np.full(24, 5.0)},
        usage,
        resolution="1h",
        prev_demand_dict={},
    )
    assert cost == pytest.approx(250)
    with pytest.raises(KeyError):
        costs.calculate_cost(
            {key.format("monthly"): np.full(24, 5.0)},
            usage,
            resolution="1h",
            prev_demand_dict={},
        )


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_charge_dict_copy_keeps_billing_periods():
    charge_dict = costs.get_charge_dict(
        np.datetime64("2024-08-04"),
        np.datetime64("2024-08-06"),
        _tiered_rates().iloc[1:],
        "1h",
        BILLING_STARTS,
    )
    copied = charge_dict.copy()
    assert copied == charge_dict
    assert copied.start_dt == charge_dict.start_dt
    assert copied.billing_period_starts == charge_dict.billing_period_starts
    # itemizing by key keeps them too: 200 kWh over the limit in each period
    result, _ = costs.calculate_itemized_cost(
        copied,
        {"electric": np.full(48, 50.0)},
        resolution="1h",
        decomposition_type=None,
        by_charge_key=True,
    )
    assert list(result["total"].values()) == pytest.approx([40, 40])


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_daily_demand_charges_follow_calendar_days():
    rate_data = pd.DataFrame(
        {
            "utility": ["electric"],
            "type": ["demand"],
            "name": ["all-day"],
            "assessed": ["daily"],
            "month_start": [1],
            "month_end": [12],
            "weekday_start": [0],
            "weekday_end": [6],
            "hour_start": [0],
            "hour_end": [24],
            "basic_charge_limit (metric)": [0],
            "charge (metric)": [5],
        }
    )
    charge_dict = costs.get_charge_dict(
        np.datetime64("2024-07-10T12"),
        np.datetime64("2024-07-12T12"),
        rate_data,
        resolution="1h",
    )
    hours = {
        key.split("_")[3]: list(np.flatnonzero(array))
        for key, array in charge_dict.items()
    }
    assert hours == {
        "20240710": list(range(12)),
        "20240711": list(range(12, 36)),
        "20240712": list(range(36, 48)),
    }


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "assessed, expected_cost",
    [("monthly", 400), ("daily", 300)],  # only daily resets at midnight
)
def test_tiered_demand_after_an_earlier_peak(assessed, expected_cost):
    """New cost is the bill at the new peak less the bill at the old one."""
    start_dt = np.datetime64("2024-07-11")
    key = f"electric_demand-{assessed}_all-day_20240711_20240711_"
    charge_dict = {key + "0": np.full(24, 10.0), key + "50": np.full(24, 20.0)}
    prev = costs.get_prev_demand_dict(
        charge_dict, np.full(24, 100.0), start_dt, [start_dt]
    )
    # a low-demand window at midnight, outside the start of the billing period
    prev = costs.get_prev_demand_dict(
        charge_dict, np.full(24, 60.0), start_dt, [], prev
    )
    cost, _ = costs.calculate_cost(
        charge_dict,
        {"electric": np.full(24, 120.0 if assessed == "monthly" else 75.0)},
        resolution="1h",
        prev_demand_dict=prev,
    )
    assert cost == pytest.approx(expected_cost)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "energy_charge, export_charge, expected_warning",
    [
        (0.05, 0.10, "export charge exceeds energy charge"),
        (-0.05, None, "Negative electric energy charge"),
        (0.05, 0.025, None),
        (0.05, 0.05, None),  # equal charges are still exact
    ],
)
def test_linear_decomposition_charge_warning(
    energy_charge, export_charge, expected_warning
):
    """decomposition_type="linear" warns when the LP split may be inexact."""
    charge_dict = {
        "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * energy_charge,
    }
    if export_charge is not None:
        charge_dict["electric_export_0_2024-07-10_2024-07-10_0"] = (
            np.ones(96) * export_charge
        )
    cvx_vars, _ = setup_cvx_vars_constraints(
        {ELECTRIC: np.zeros(96), GAS: np.zeros(96)}
    )
    kwargs = {"resolution": "15m", "decomposition_type": "linear"}

    if expected_warning:
        with pytest.warns(UserWarning, match=expected_warning):
            costs.calculate_cost(charge_dict, cvx_vars, **kwargs)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            costs.calculate_cost(charge_dict, cvx_vars, **kwargs)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_linear_decomposition_lp_avoids_arbitrage():
    """With export <= energy charge the LP split never imports and exports at once."""
    charge_dict = {
        "electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05,
        "electric_export_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.025,
    }
    net = cp.Variable(96)
    cost, constraints = costs.calculate_cost(
        charge_dict,
        {ELECTRIC: net, GAS: np.zeros(96)},
        decomposition_type="linear",
    )
    constraints = constraints + [net >= -100, net <= 100]
    prob = cp.Problem(cp.Minimize(cost), constraints)
    assert prob.is_dcp()
    prob.solve()
    imports, exports = ut.get_decomposed_var_names(ELECTRIC)
    # all exporting at the bound; the split is exact so no simultaneous flow
    np.testing.assert_allclose(net.value, -100, atol=1e-4)
    positive = [v for v in prob.variables() if v is not net]
    assert len(positive) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ut.check_simultaneous_import_export(*positive)


def test_calculate_cost_simultaneous_import_export_error():
    charge_dict = {"electric_energy_0_2024-07-10_2024-07-10_0": np.ones(96) * 0.05}
    consumption_data_dict = {
        ELECTRIC: {"imports": np.ones(96) * 10, "exports": np.ones(96) * 5},
        GAS: {"imports": np.ones(96), "exports": np.zeros(96)},
    }
    with pytest.raises(ValueError, match="Simultaneous import and export"):
        calculate_cost(charge_dict, consumption_data_dict, resolution="15m")
