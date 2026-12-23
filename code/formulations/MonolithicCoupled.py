"""Monolithic-Coupled (Section 3): investment and operation in one model.

The state of charge runs through the whole horizon. This is the reference formulation.
"""
import gurobipy as gp

from primitives.investment import add_investment, read_investment
from primitives.operational_block import add_operational_block

DAYWISE = False


def build(instance, min_units=None, env=None, daywise=DAYWISE):
    """One investment (1)-(4), and one operational block (5)-(21) per configuration."""
    model = gp.Model("monolithic", env=env)
    gamma, C = add_investment(model, instance, min_units)
    for configuration in instance.configurations:
        add_operational_block(model, C, configuration, instance.p, instance.q,
                              instance.parameters, daywise=daywise,
                              prefix=f"{configuration.name}_")
    model.update()
    return model, gamma


def solve(instance, time_limit=None, n_workers=None, min_units=None, verbose=True,
          daywise=DAYWISE):
    """Returns an `Investment`. `n_workers` is the number of threads Gurobi may use."""
    with gp.Env(params={"OutputFlag": int(verbose)}) as env:
        model, gamma = build(instance, min_units, env, daywise)
        if time_limit is not None:
            model.Params.TimeLimit = time_limit
        if n_workers is not None:
            model.Params.Threads = n_workers
        model.optimize()
        return read_investment(model, gamma)
