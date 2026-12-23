"""BD-Coupled (Section 4): Benders decomposition of Monolithic-Coupled.

Main problem: the investment, and the state of charge at every midnight.
Subproblems:  one per configuration and day; the smallest violation for that proposal.
"""
import os

import gurobipy as gp

from primitives.benders import (add_boundary_soc, make_subproblem_data,
                                solve_with_feasibility_cuts, subproblem_solver)
from primitives.investment import add_investment, read_investment


def build_main_problem(instance, env=None, coupled=True):
    """The investment (1)-(4) and the boundary states of charge (22)-(23), without any cuts."""
    model = gp.Model("main_problem", env=env)
    gamma, C = add_investment(model, instance)
    E_b = add_boundary_soc(model, C, instance) if coupled and instance.n_days > 1 else None
    model.update()
    return model, gamma, C, E_b


def solve(instance, time_limit=None, n_workers=None, verbose=True, coupled=True):
    """Returns an `Investment`. `n_workers` processes solve the subproblems (default: all cores).

    On Windows and macOS a script that calls this with more than one worker needs the usual
    `if __name__ == "__main__":` guard. In a notebook it works as is.
    """
    coupled = coupled and instance.n_days > 1
    n_workers = n_workers or os.cpu_count()
    with gp.Env(params={"OutputFlag": 0}) as env:
        model, gamma, C, E_b = build_main_problem(instance, env, coupled)
        if time_limit is not None:
            model.Params.TimeLimit = time_limit
        with subproblem_solver(make_subproblem_data(instance, coupled), n_workers) as solver:
            iterations = solve_with_feasibility_cuts(model, instance, C, E_b, solver, verbose)
        return read_investment(model, gamma, iterations)
