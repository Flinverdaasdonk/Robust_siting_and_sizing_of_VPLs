"""Load an instance: grid configurations, load profiles, and the preprocessing of Section 6.

    instance = load_instance("experiment_value_of_robust_siting/data", ["w0", "w5"])
    instance = load_instance("experiment_computational_scaling/data", case="1G7D")

Everything in the returned `Instance` that carries power is in per unit of `S_base_kW`.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .network import Network, dc_flows, load_network

HOURS_PER_DAY = 24


@dataclass(frozen=True)
class Parameters:
    """The settings of the paper's experiments (Sections 3 and 6)."""
    unit_size_kWh: float = 1000.0      # C^base, one storage unit is 1 MWh
    max_units_per_node: int = 1000     # Gamma^max, far above what any investment uses
    c_rate: float = 1.0                # power per installed energy [1/h]
    line_facets: int = 16              # K_line, sides of the apparent-power polygon (17)

    # Scales the inverter octagon (7)-(10). 1 is what every published result was computed with:
    # the octagon AROUND the circle of radius c_rate * C. cos(pi/8) gives the octagon INSIDE it.
    kappa_8: float = 1.0

    v_ref: float = 1.0                 # slack-node voltage [p.u.]
    v_min: float = 0.95                # voltage band [p.u.]
    v_max: float = 1.05
    ldf_correction: float = 0.0015     # Delta V_max: LinDistFlow overestimates the voltage

    # Congestion is introduced by dividing the nameplate rating of every cable more than
    # `unscaled_hops` hops away from the slack node by `rating_divisor`.
    rating_divisor: float = 2.0
    unscaled_hops: int = 2

    # A wide box on the squared voltage that is never active: it only gives Gurobi finite bounds.
    v_sq_box: tuple = (0.75 ** 2, 1.25 ** 2)


@dataclass
class Configuration:
    """One grid configuration omega, in per unit."""
    network: Network
    r: np.ndarray                  # per edge
    x: np.ndarray                  # per edge
    apparent_limit: np.ndarray     # V_min * I_max per edge: (16) and (21) combined
    violation_scale: np.ndarray    # per edge: the largest apparent_limit in its MV grid

    @property
    def name(self):
        return self.network.name


@dataclass
class Instance:
    configurations: list           # list[Configuration], the set Omega that is optimized for
    p: np.ndarray                  # active load (T, N), positive = consumption
    q: np.ndarray                  # reactive load (T, N)
    candidates: np.ndarray         # boolean per node: may it host storage?
    node_ids: list                 # node id of each position
    days: list                     # day of the year of each modelled day
    S_base_kW: float
    parameters: Parameters = field(default_factory=Parameters)

    @property
    def n_nodes(self):
        return self.p.shape[1]

    @property
    def n_days(self):
        return len(self.days)

    @property
    def unit_size(self):
        """C^base in per unit (energy in units of S_base * 1 h)."""
        return self.parameters.unit_size_kWh / self.S_base_kW

    def restricted_to(self, names):
        """The same instance with only these configurations.

        `candidates` and `S_base_kW` are kept, so investments for different sets of
        configurations are chosen from the same nodes and can be compared.
        """
        by_name = {c.name: c for c in self.configurations}
        return Instance([by_name[n] for n in names], self.p, self.q, self.candidates,
                        self.node_ids, self.days, self.S_base_kW, self.parameters)


def load_instance(data_dir, configurations=None, case=None, days=None, parameters=None):
    """Read `data_dir` and preprocess it as in Section 6.

    configurations  names such as ["w0", "w5"]; None = all of them
    case            "1G7D", "2G14D", ...: only for the computational-scaling data
    days            how many of the days to keep (the first ones); None = all
    """
    data_dir = Path(data_dir)
    parameters = parameters or Parameters()
    if case is None:
        grid_dir, p_file, q_file = (data_dir / "grids", data_dir / "p_profiles.csv",
                                    data_dir / "q_profiles.csv")
    else:
        grid_dir, p_file, q_file = (data_dir / "grids" / case, data_dir / f"p_profiles/{case}.csv",
                                    data_dir / f"q_profiles/{case}.csv")

    p_kW, node_ids, day_list = read_profiles(p_file, days)
    q_kvar, _, _ = read_profiles(q_file, days)
    networks = [load_network(f) for f in sorted(grid_dir.glob("w*.json"), key=_natural_order)]

    # Both of these are taken over ALL configurations in the data folder, also when only some
    # are optimized for: see Instance.restricted_to.
    S_base_kW = max(np.hypot(dc_flows(n, p_kW), dc_flows(n, q_kvar)).max() for n in networks)
    candidates = np.any([candidate_nodes(n) for n in networks], axis=0)

    instance = Instance([to_per_unit(n, S_base_kW, parameters) for n in networks],
                        p_kW / S_base_kW, q_kvar / S_base_kW, candidates, node_ids, day_list,
                        float(S_base_kW), parameters)
    return instance if configurations is None else instance.restricted_to(configurations)


def _natural_order(path):
    number = re.fullmatch(r"w(\d+)", path.stem)
    return (0, int(number[1])) if number else (1, 0)          # w0, w1, ..., w36, wF


def read_profiles(path, days=None):
    """(values (T, N), node ids, day of the year per day) of a profile CSV [kW or kvar]."""
    table = pd.read_csv(path, float_precision="round_trip")
    values = table.drop(columns=["day_of_year", "hour"])
    day_list = table["day_of_year"].to_numpy()[::HOURS_PER_DAY].tolist()
    if days is not None:
        day_list = day_list[:days]
        values = values.iloc[:days * HOURS_PER_DAY]
    return values.to_numpy(float), [int(c) for c in values.columns], day_list


def to_per_unit(net, S_base_kW, par):
    """Current limits with the congestion of Section 6, and everything in per unit."""
    edge_kV = np.array([net.u_rated_kV[i] for i, _ in net.edges])
    Z_base = edge_kV ** 2 * 1e3 / S_base_kW

    # Current limit, expressed as the apparent power [kVA] the cable carries at nominal voltage.
    rating = np.sqrt(3.0) * edge_kV * net.i_n
    hops = hops_from_slack(net)
    rating = np.where(hops <= par.unscaled_hops, rating, rating / par.rating_divisor)

    apparent_limit = par.v_min * rating / S_base_kW
    edge_grid = np.array([net.mv_grid[j] for _, j in net.edges])
    scale = np.array([apparent_limit[edge_grid == g].max() for g in edge_grid])
    return Configuration(net, net.r / Z_base, net.x / Z_base, apparent_limit, scale)


def hops_from_slack(net):
    """Per edge: 1 for cables at the slack node, 2 for the next ones, and so on."""
    depth = nx.multi_source_dijkstra_path_length(net.graph, set(net.slack_nodes), weight=None)
    return np.array([1 + min(depth[i], depth[j]) for i, j in net.edges])


def candidate_nodes(net):
    """Eq. (32) for one configuration: slack nodes, leaves, branch nodes and series midpoints."""
    degree = dict(net.graph.degree())
    chosen = {n for n, d in degree.items() if d == 1 or d >= 3} | set(net.slack_nodes)

    hops = nx.multi_source_dijkstra_path_length(net.graph, set(net.slack_nodes), weight=None)
    in_series = net.graph.subgraph([n for n, d in degree.items() if d == 2])
    for component in nx.connected_components(in_series):
        if len(component) < 3:
            continue                       # one or two nodes have no midpoint
        path = walk(in_series.subgraph(component))
        middles = [path[(len(path) - 1) // 2], path[len(path) // 2]]
        chosen.add(min(middles, key=hops.get))       # even length: the one nearer the slack node

    mask = np.zeros(net.n_nodes, dtype=bool)
    mask[list(chosen)] = True
    return mask


def walk(series):
    """The nodes of a path graph in order, starting at its end with the smallest position."""
    ends = sorted(n for n, d in series.degree() if d <= 1)
    path = [ends[0] if ends else min(series)]
    while True:
        following = sorted(n for n in series.neighbors(path[-1]) if n not in path)
        if not following:
            return path
        path.append(following[0])
