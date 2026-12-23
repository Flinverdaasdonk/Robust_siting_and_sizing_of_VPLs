"""One grid configuration as a directed graph, and its DC power flow (used for the unit base).

Nodes are referred to by POSITION (0, 1, ...) in the sorted list of node ids, which is also the
column order of the load profiles.
"""
import json
from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class Network:
    name: str             # "w0", "w1", ..., "wF"
    graph: nx.Graph       # undirected, nodes = positions, every edge is a closed cable
    slack_nodes: list     # one per MV grid
    edges: list           # directed (i, j); the position in this list is the edge's column
    r: np.ndarray         # resistance [ohm], per edge
    x: np.ndarray         # reactance [ohm], per edge
    i_n: np.ndarray       # nameplate current rating [A], per edge
    u_rated_kV: np.ndarray  # rated voltage, per node
    mv_grid: np.ndarray   # which MV grid (connected component) each node belongs to
    cycle_edges: list     # columns of the edges that lie on a cycle
    into: dict            # node -> columns of the edges pointing into it   (parents, set P(j))
    out_of: dict          # node -> columns of the edges leaving it         (children, set H(j))

    @property
    def n_nodes(self):
        return len(self.u_rated_kV)


def load_network(path):
    """Read one `grids/w<k>.json` (power-grid-model layout: node, line, source, sym_load)."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    node_ids = raw["node"]["id"]
    if node_ids != sorted(node_ids):
        raise ValueError(f"{path}: node ids are not sorted")
    position = {node: k for k, node in enumerate(node_ids)}
    line = raw["line"]

    graph = nx.Graph()
    graph.add_nodes_from(range(len(node_ids)))
    row_of = {}
    for row, (a, b) in enumerate(zip(line["from_node"], line["to_node"])):
        a, b = position[a], position[b]
        if frozenset((a, b)) in row_of:
            raise ValueError(f"{path}: parallel cables are not supported")
        graph.add_edge(a, b)
        row_of[frozenset((a, b))] = row

    slack_nodes = [position[n] for n in raw["source"]["node"]]
    edges, mv_grid = orient_edges(graph, slack_nodes)
    rows = [row_of[frozenset(e)] for e in edges]

    bridges = {frozenset(e) for e in nx.bridges(graph)}
    into = {n: [] for n in graph}
    out_of = {n: [] for n in graph}
    for e, (i, j) in enumerate(edges):
        out_of[i].append(e)
        into[j].append(e)

    return Network(
        name=str(path).replace("\\", "/").split("/")[-1].removesuffix(".json"),
        graph=graph, slack_nodes=slack_nodes, edges=edges,
        r=np.array(line["r1"], float)[rows], x=np.array(line["x1"], float)[rows],
        i_n=np.array(line["i_n"], float)[rows],
        u_rated_kV=np.array(raw["node"]["u_rated"], float) / 1e3,
        mv_grid=mv_grid,
        cycle_edges=[e for e, edge in enumerate(edges) if frozenset(edge) not in bridges],
        into=into, out_of=out_of)


def orient_edges(graph, slack_nodes):
    """Give every cable one direction, away from the slack node.

    Edges of a breadth-first tree point away from the slack node. A cable that closes a cycle
    points from its endpoint nearer to the slack node to the other one. Flows are signed, so
    the choice is only a convention, but every constraint has to use the same one.
    """
    edges, depth = [], {}
    mv_grid = np.full(graph.number_of_nodes(), -1)
    for k, s in enumerate(slack_nodes):
        edges += list(nx.bfs_edges(graph, s))
        for node, d in nx.single_source_shortest_path_length(graph, s).items():
            if mv_grid[node] >= 0:
                raise ValueError("two slack nodes in one connected grid")
            depth[node], mv_grid[node] = d, k
    if (mv_grid < 0).any():
        raise ValueError("some nodes are not connected to a slack node")
    in_tree = {frozenset(e) for e in edges}
    for a, b in graph.edges():
        if frozenset((a, b)) not in in_tree:
            edges.append((a, b) if (depth[a], a) <= (depth[b], b) else (b, a))
    return edges, mv_grid


def dc_flows(net, injections):
    """DC power flow for each row of `injections` (T, N): the flow on every edge, (T, E)."""
    N, E = net.n_nodes, len(net.edges)
    incidence = np.zeros((E, N))
    for e, (i, j) in enumerate(net.edges):
        incidence[e, i], incidence[e, j] = 1.0, -1.0
    B_line = incidence / net.x[:, None]
    keep = np.setdiff1d(np.arange(N), net.slack_nodes)
    angles = np.zeros_like(injections, dtype=float)
    B = (incidence.T @ B_line)[np.ix_(keep, keep)]
    angles[:, keep] = np.linalg.solve(B, injections[:, keep].T).T
    return angles @ B_line.T
