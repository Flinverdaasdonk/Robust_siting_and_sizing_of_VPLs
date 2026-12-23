"""Second stage: operating the storage in ONE grid configuration, over T consecutive hours.

This is the only place where storage operation and power flow are written down. The monolithic
formulations add one block per configuration over the whole horizon. A Benders subproblem is one
block over a single day. What differs between them is set by two switches:

    daywise       False: one state-of-charge trajectory over all hours,       (5)-(6)
                  True:  a separate trajectory for every day,                 (30)-(31)
    soft_limits   False: voltage and current limits are constraints,          (20)-(21)
                  True:  they may be violated, and the violation is priced,   (26)-(28)
"""
from types import SimpleNamespace

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .instance import HOURS_PER_DAY


def add_operational_block(model, C, configuration, p, q, parameters, daywise=False,
                          soft_limits=False, prefix=""):
    """Add the variables and constraints for `configuration`. `C` is the installed capacity.

    p, q: load (T, N) in per unit, positive = consumption. The time step is one hour, so power
    and the change of the state of charge have the same number.
    """
    net, par = configuration.network, parameters
    (T, N), n_edges = p.shape, len(net.edges)
    free = -GRB.INFINITY

    # ---- variables ----
    E = model.addMVar((T + 1, N), lb=0, name=f"{prefix}E")               # state of charge
    p_sd = model.addMVar((T, N), lb=free, name=f"{prefix}p_sd")          # storage, > 0 charges
    q_sd = model.addMVar((T, N), lb=free, name=f"{prefix}q_sd")
    P = model.addMVar((T, n_edges), lb=free, name=f"{prefix}P")          # power flow per cable
    Q = model.addMVar((T, n_edges), lb=free, name=f"{prefix}Q")
    v = model.addMVar((T, N), lb=par.v_sq_box[0], ub=par.v_sq_box[1],    # SQUARED voltage
                      name=f"{prefix}v")

    # ---- storage operation ----
    model.addConstr(E <= C, name=f"{prefix}energy_bounds")                                # (5)
    day_starts = range(HOURS_PER_DAY, T, HOURS_PER_DAY) if daywise else ()
    if len(day_starts):
        # A day begins at a state of charge of its own instead of where yesterday ended.
        E_start = model.addMVar((len(day_starts), N), lb=0, name=f"{prefix}E_start")
        model.addConstr(E_start <= C, name=f"{prefix}energy_bounds_day_start")            # (30)
        start_of = {t: E_start[k, :] for k, t in enumerate(day_starts)}
        for t in range(T):
            model.addConstr(E[t + 1, :] == start_of.get(t, E[t, :]) + p_sd[t, :],
                            name=f"{prefix}energy_dynamics[{t}]")                         # (31)
    else:
        model.addConstr(E[1:] == E[:-1] + p_sd, name=f"{prefix}energy_dynamics")          # (6)

    # Inverter: a regular octagon in the (p, q) plane.                                (7)-(10)
    power = par.c_rate * C
    for k in range(8):
        angle = 2 * np.pi * k / 8
        a, b = np.cos(angle), np.sin(angle)
        if k in (0, 4):         # facets on p only; written without rounding noise on q
            model.addConstr(a * p_sd <= par.kappa_8 * power, name=f"{prefix}inverter[{k}]")
        else:
            model.addConstr(a * p_sd + b * q_sd <= par.kappa_8 * power,
                            name=f"{prefix}inverter[{k}]")

    # Virtual power line: what one unit charges, others discharge in the same hour.        (11)
    model.addConstr(p_sd.sum(axis=1) == 0, name=f"{prefix}net_zero_power")

    # ---- LinDistFlow ----
    for j in range(N):
        if j in net.slack_nodes:
            continue                                # the slack node's power is unrestricted
        into, out_of = net.into[j], net.out_of[j]
        model.addConstr(P[:, into].sum(axis=1) == p[:, j] + p_sd[:, j] + _total(P, out_of),
                        name=f"{prefix}active_balance[{j}]")                              # (12)
        model.addConstr(Q[:, into].sum(axis=1) == q[:, j] + q_sd[:, j] + _total(Q, out_of),
                        name=f"{prefix}reactive_balance[{j}]")                            # (13)
    for e, (i, j) in enumerate(net.edges):
        r, x = configuration.r[e], configuration.x[e]
        model.addConstr(v[:, j] == v[:, i] - 2 * (r * P[:, e] + x * Q[:, e]),
                        name=f"{prefix}voltage_drop[{i},{j}]")                            # (14)
    for s in net.slack_nodes:
        model.addConstr(v[:, s] == par.v_ref ** 2, name=f"{prefix}slack_voltage[{s}]")    # (15)

    # Cycle equations. On a cable that is not part of a cycle, (18) only defines the angle
    # difference and restricts nothing, so it is left out there.
    if net.cycle_edges:
        theta = model.addMVar((T, N), lb=free, name=f"{prefix}theta")
        for s in net.slack_nodes:
            model.addConstr(theta[:, s] == 0, name=f"{prefix}slack_angle[{s}]")           # (19)
        for e in net.cycle_edges:
            i, j = net.edges[e]
            r, x = configuration.r[e], configuration.x[e]
            model.addConstr(x * P[:, e] - r * Q[:, e]
                            == par.v_ref ** 2 * (theta[:, i] - theta[:, j]),
                            name=f"{prefix}cycle[{i},{j}]")                               # (18)

    # ---- grid limits ----
    limited = [i for i in range(N) if i not in net.slack_nodes]
    v_low = (par.v_min + par.ldf_correction) ** 2
    v_high = par.v_max ** 2
    violation = None
    excess_v = excess_S = None
    if soft_limits:
        excess_v = model.addMVar((T, N), lb=0, name=f"{prefix}excess_v")
        excess_S = model.addMVar((T, n_edges), lb=0, name=f"{prefix}excess_S")
        # (28). One variable covers both sides of the voltage band, since only one side can be
        # exceeded at a time. The excess current is measured relative to the largest limit in
        # the same MV grid: the unit in which exp1_remaining_congestion is reported.
        violation = SimpleNamespace(
            current=(excess_S @ (1.0 / configuration.violation_scale)).sum(),
            voltage=(1.0 / par.v_ref ** 2) * excess_v.sum())

    for i in limited:
        slack = excess_v[:, i] if soft_limits else 0
        model.addConstr(v[:, i] <= v_high + slack, name=f"{prefix}voltage_upper[{i}]")  # (20/26)
        model.addConstr(v[:, i] >= v_low - slack, name=f"{prefix}voltage_lower[{i}]")

    # Apparent power S >= (P cos + Q sin) / cos(pi/K) for every facet (17), current I = S / V_min
    # (16) and limit I <= I_max (21), with S and I substituted out: one row per facet.
    K = par.line_facets
    for k in range(K):
        angle = np.pi / K + 2 * np.pi * k / K
        a, b = np.cos(angle) / np.cos(np.pi / K), np.sin(angle) / np.cos(np.pi / K)
        limit = np.tile(configuration.apparent_limit, (T, 1))
        model.addConstr(a * P + b * Q <= (limit + excess_S if soft_limits else limit),
                        name=f"{prefix}current_limit[{k}]")                             # (21/27)

    return SimpleNamespace(E=E, p_sd=p_sd, q_sd=q_sd, P=P, Q=Q, v=v, violation=violation)


def _total(flow, columns):
    return flow[:, columns].sum(axis=1) if columns else 0
