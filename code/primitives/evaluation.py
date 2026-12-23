"""Evaluate and repair a GIVEN investment. Section 7: exp1, exp2 and exp3."""
from dataclasses import dataclass, replace

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .investment import units_vector
from .operational_block import add_operational_block

FEASIBLE = 1e-6       # a total violation up to this value counts as zero


@dataclass
class Operation:
    """The best operation of a given investment in one configuration."""
    configuration: str
    violation: float             # current + voltage; 0 = all congestion resolved
    current_violation: float     # sum over hours of excess / largest limit in the MV grid
    voltage_violation: float     # sum over hours of excess squared voltage [p.u.^2]
    p_sd_kW: np.ndarray          # (T, N) storage power, positive = charging
    q_sd_kvar: np.ndarray
    soc_kWh: np.ndarray          # (T + 1, N)

    @property
    def feasible(self):
        return self.violation <= FEASIBLE


def operate(instance, units, daywise=False):
    """exp0a / exp1: the smallest violation that `units` can reach, per configuration.

    units: {node position: number of units}; {} evaluates the grid without storage. This is a
    Benders subproblem over the whole horizon, one linear program per configuration.
    """
    C_fixed = instance.unit_size * units_vector(units, instance.n_nodes)
    kW = instance.S_base_kW
    out = []
    for configuration in instance.configurations:
        with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
            C = model.addMVar(instance.n_nodes, name="C")
            model.addConstr(C == C_fixed)
            block = add_operational_block(model, C, configuration, instance.p, instance.q,
                                          instance.parameters, daywise=daywise, soft_limits=True)
            model.setObjective(block.violation.current + block.violation.voltage, GRB.MINIMIZE)
            model.optimize()
            if model.Status != GRB.OPTIMAL:
                raise RuntimeError(f"{configuration.name}: Gurobi status {model.Status}")
            current = float(np.sum(block.violation.current.getValue()))
            voltage = float(np.sum(block.violation.voltage.getValue()))
            out.append(Operation(configuration.name, current + voltage, current, voltage,
                                 block.p_sd.X * kW, block.q_sd.X * kW, block.E.X * kW))
    return out


def repair(instance, units, new_sites, **solver_options):
    """exp2 (`new_sites=True`) / exp3 (`new_sites=False`): the fewest units to ADD to `units`.

    exp3 may only extend nodes that already have storage, which can be infeasible.
    """
    from formulations import MonolithicCoupled
    if not new_sites:
        occupied = units_vector(units, instance.n_nodes) > 0
        instance = replace(instance, candidates=occupied)
    return MonolithicCoupled.solve(instance, min_units=units, **solver_options)
