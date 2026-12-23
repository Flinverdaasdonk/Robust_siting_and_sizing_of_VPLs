"""First stage: how many storage units to install at each node. Equations (1)-(4)."""
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB


def add_investment(model, instance, min_units=None):
    """Add gamma, C and the objective. Returns (gamma, C).

    min_units  units per node that are already installed, as {node position: units}: the
               investment may only add to them. Used for the repairs of Section 7.
    """
    N = instance.n_nodes
    gamma = model.addMVar(N, vtype=GRB.INTEGER, lb=0,
                          ub=instance.parameters.max_units_per_node, name="gamma")     # (2)
    C = model.addMVar(N, lb=0, name="C")
    for i in np.flatnonzero(~instance.candidates):
        model.addConstr(gamma[i] == 0, name=f"candidates[{i}]")                         # (3)
    model.addConstr(C == instance.unit_size * gamma, name="sizing")                     # (4)
    if min_units:
        gamma.LB = units_vector(min_units, N)
    model.setObjective(gp.quicksum(gamma.tolist()), GRB.MINIMIZE)                       # (1)
    return gamma, C


def units_vector(units, n_nodes):
    """{node position: units} as an array. Keys may be strings, as in results.json."""
    vector = np.zeros(n_nodes)
    for node, number in units.items():
        vector[int(node)] = number
    return vector


@dataclass
class Investment:
    """What a formulation returns."""
    units: dict           # {node position: number of units}, None if no solution was found
    status: str           # "OPTIMAL", "TIME_LIMIT", "INFEASIBLE", ...
    lower_bound: float
    gap: float
    runtime: float        # seconds
    iterations: list      # Benders only: one dict per main-problem proposal

    @property
    def total_units(self):
        return None if self.units is None else sum(self.units.values())

    def __str__(self):
        text = f"{self.status} after {self.runtime:.1f} s, lower bound {self.lower_bound:g}"
        if self.units is None:
            return text + ", no solution found"
        return text + f"\n{self.total_units} units: {self.units}"


STATUS = {getattr(GRB.Status, name): name for name in dir(GRB.Status) if name.isupper()}


def read_investment(model, gamma, iterations=()):
    """The outcome of a solved monolithic or main problem."""
    found = model.SolCount > 0
    units = None
    if found:
        units = {int(i): int(round(g)) for i, g in enumerate(gamma.X) if round(g) > 0}
    return Investment(units, STATUS[model.Status], model.ObjBound,
                      model.MIPGap if found else float("inf"), model.Runtime, list(iterations))
