"""Rebuild the figures of Section 7 and its appendix from results/summary.csv. Solves nothing.

    python make_figures.py            # writes figures/*.png and figures/*.pdf

    heatmap_exp1, heatmap_exp2, heatmap_exp3   one detailed heatmap per experiment
    heatmap_merged                             the three in one figure (appendix)
    value_a, value_b, value_c                  summary per storage investment (Section 7)

Rows are storage investments, named after the configurations they were determined for; columns
are the configurations they are evaluated on.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
FEASIBLE = 1e-6                       # a total violation up to this value counts as zero

RAMP = LinearSegmentedColormap.from_list("ramp", [
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
GREEN, RED, GREY = "#0ca30c", "#d03b3b", "#f0efec"   # feasible as is, needs a new site, missing
INK, MUTED, GRID, BAR = "#0b0b0b", "#898781", "#e4e4e0", "#5b6b7b"
BLUE, ORANGE, REPAIRED = "#2a78d6", "#eb6834", "#6da7ec"

plt.rcParams.update({"font.size": 7, "axes.labelsize": 8, "axes.linewidth": .6,
                     "legend.fontsize": 7, "pdf.fonttype": 42})


# ---- the results -----------------------------------------------------------------------------
class Results:
    """The three experiments as (rows x columns) arrays.

    violation   exp1, remaining violation in % of the worst violation without storage
    added[2|3]  exp2/exp3, units added by the repair; 0 = feasible as is, inf = infeasible
    unproven[2|3]  True where the repair is not proven optimal
    """

    def __init__(self):
        table = pd.read_csv(HERE / "results" / "summary.csv")
        parts = {name[:4 if name[3] != "0" else 5]: part
                 for name, part in table.groupby("experiment")}
        no_storage = parts["exp0a"].set_index("evaluated_on")["total_violation"]
        installed = parts["exp0b"].set_index("siting")
        self.rows, self.cols = list(installed.index), list(no_storage.index)
        self.installed = installed["units"].astype(int).to_numpy()
        self.proven = (installed["status"] == "OPTIMAL").to_numpy()
        self.n_single = sum("-" not in r for r in self.rows)

        def grid(part, column):
            wide = part.pivot(index="siting", columns="evaluated_on", values=column)
            return wide.reindex(index=self.rows, columns=self.cols).to_numpy()

        worst = no_storage.max()
        self.no_storage = 100 * no_storage.to_numpy() / worst
        total = grid(parts["exp1"], "total_violation")
        self.violation = np.where(total <= FEASIBLE, 0, 100 * total / worst)
        self.added, self.unproven = {}, {}
        for k in (2, 3):
            status = grid(parts[f"exp{k}"], "status")
            units = grid(parts[f"exp{k}"], "units_added").astype(float)
            self.added[k] = np.where(status == "INFEASIBLE", np.inf, units)
            self.unproven[k] = ~np.isin(status, ["OPTIMAL", "INFEASIBLE", "FEASIBLE_ZERO"])

    def trained_on(self, row):
        """Column positions of the configurations an investment was determined for."""
        name = self.rows[row]
        if "-" not in name:
            return [self.cols.index(name)]
        first, last = map(int, re.fullmatch(r"w(\d+)-(\d+)", name).groups())
        return [self.cols.index(f"w{k}") for k in range(first, last + 1)]


def omega(name):
    """'w16' -> omega_16, 'w21-24' -> omega_21-24."""
    index = name[1:].replace("-", r"\text{–}").replace("F", r"\mathrm{F}")
    return rf"$\omega_{{{index}}}$"


def colours(values, vmax):
    out = RAMP(np.clip(np.where(np.isfinite(values), values, 0) / vmax, 0, 1))
    out[values == 0] = matplotlib.colors.to_rgba(GREEN)
    out[np.isinf(values)] = matplotlib.colors.to_rgba(RED)
    out[np.isnan(values)] = matplotlib.colors.to_rgba(GREY)
    return out


def largest(*arrays):
    return max(a[np.isfinite(a)].max() for a in arrays)


def save(fig, name, **kwargs):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, **kwargs)
    plt.close(fig)
    print("wrote", OUT / name)


def bare(ax, *keep):
    for side in ax.spines:
        ax.spines[side].set_visible(side in keep)


def label_matrix(ax, res, box_width):
    """Tick labels, the line under the single-configuration rows, boxes around training sets."""
    ax.set_xticks(range(len(res.cols)), [omega(c) for c in res.cols], rotation=90)
    ax.set_yticks(range(len(res.rows)), [omega(r) for r in res.rows])
    ax.tick_params(length=0, pad=2)
    ax.axhline(res.n_single - .5, color=INK, lw=.8)
    for i in range(len(res.rows)):
        js = res.trained_on(i)
        ax.add_patch(Rectangle((js[0] - .5, i - .5), len(js), 1, fill=False, edgecolor=INK,
                               linewidth=box_width, zorder=4))
    ax.set_xlabel("evaluated on")
    ax.set_ylabel("storage investment determined on")


# ---- one heatmap per experiment --------------------------------------------------------------
def heatmap(res, experiment):
    exp1 = experiment == 1
    values = res.violation if exp1 else res.added[experiment]
    vmax = largest(values)
    fig = plt.figure(figsize=(11, 11))
    left, bottom, width, height = .08, .07, .74, .77 if exp1 else .88
    ax = fig.add_axes([left, bottom, width, height])
    ax.imshow(colours(values, vmax), aspect="auto", interpolation="nearest")
    label_matrix(ax, res, 1.2)
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v) and v > 0:
            text = ("<1" if v < .5 else f"{v:.0f}") if exp1 else f"{v:.0f}"
            if not exp1 and res.unproven[experiment][i, j]:
                text += "*"
            ax.text(j, i, text, ha="center", va="center", fontsize=6,
                    color="white" if v > .55 * vmax else INK)

    if exp1:                                         # on top: the violation without storage
        side = fig.add_axes([left, bottom + height + .01, width, .11], sharex=ax)
        bars = side.bar(range(len(res.cols)), res.no_storage, width=.7, color=BAR)
        side.bar_label(bars, fmt="%.0f", fontsize=6)
        side.set_ylabel("without\nstorage (%)")
        side.set_ylim(0, 112)
        side.tick_params(axis="x", labelbottom=False, length=0)
        bare(side, "left")
    else:                                            # on the right: the units installed
        side = fig.add_axes([left + width + .01, bottom, .07, height], sharey=ax)
        for i, units in enumerate(res.installed):
            side.barh(i, units, height=.7, color=BAR if res.proven[i] else "white",
                      edgecolor=BAR, hatch=None if res.proven[i] else "////", linewidth=.6)
            side.text(units, i, f" {units}", va="center", fontsize=6)
        side.set_xticks([])
        side.set_xlabel("units installed\n(hatched: not\nproven optimal)")
        side.tick_params(axis="y", labelleft=False, length=0)
        bare(side)
    bar_axis = fig.add_axes([left + width + (.02 if exp1 else .11), bottom, .012, height])
    fig.colorbar(ScalarMappable(Normalize(0, vmax), RAMP), cax=bar_axis, label=(
        "remaining violation (% of the worst violation without storage)" if exp1
        else "units added (*: not proven optimal)"))
    handles = [Patch(color=GREEN), Patch(facecolor="none", edgecolor=INK)]
    labels = ["feasible as is", "determined on"]
    if experiment == 3:
        handles.append(Patch(color=RED))
        labels.append("needs a new site")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    save(fig, f"heatmap_exp{experiment}")


# ---- the three experiments in one heatmap (appendix) -----------------------------------------
def merged_heatmap(res):
    """Every cell has three stripes: exp1, exp2, exp3."""
    stripes = [res.violation, res.added[2], res.added[3]]
    vmax = [largest(res.violation)] + 2 * [largest(res.added[2], res.added[3])]
    n_rows, n_cols = res.violation.shape
    fig = plt.figure(figsize=(7.4, 4.9))
    left, bottom, width, height = .095, .14, .715, .72
    ax = fig.add_axes([left, bottom, width, height])
    gap, stripe = .10, .28                           # between the cells; width of a stripe
    for k, (values, top) in enumerate(zip(stripes, vmax)):
        x = np.arange(n_cols) - .5 + gap / 2 + k * (stripe + .03)
        for i in range(n_rows):
            ax.bar(x, 1 - 2 * gap, width=stripe, bottom=i - .5 + gap, align="edge",
                   color=colours(values[i], top), linewidth=0)
    for j in range(1, n_cols):
        ax.axvline(j - .5, color="#9a9a96", lw=.5)
    for i in range(1, n_rows):
        ax.axhline(i - .5, color="#9a9a96", lw=.5)
    ax.set_xlim(-.5, n_cols - .5)
    ax.set_ylim(n_rows - .5, -.5)
    label_matrix(ax, res, .9)
    ax.tick_params(axis="y", labelsize=6.5)
    bare(ax)

    top = fig.add_axes([left, bottom + height + .01, width, .11], sharex=ax)
    top.bar(range(n_cols), res.no_storage, width=.8, color=BAR)
    for j, v in enumerate(res.no_storage):
        top.text(j, v - 5, f"{v:.0f}", rotation=90, ha="center", va="top", fontsize=6,
                 color="white")
    top.set_ylabel("w/o storage\n(%)", fontsize=7)
    top.tick_params(axis="x", labelbottom=False, length=0)
    bare(top, "left")

    side = fig.add_axes([left + width + .008, bottom, .09, height], sharey=ax)
    side.barh(range(n_rows), res.installed, height=.88, color=BAR)
    for i, units in enumerate(res.installed):
        side.text(units - 5, i, units, ha="right", va="center", fontsize=5, color="white")
    side.set_title("units\ninstalled", fontsize=7, pad=2)
    side.set_xticks([])
    side.tick_params(axis="y", labelleft=False, length=0)
    bare(side)

    for bar_bottom, bar_max, label in ((bottom + .38, vmax[0], "violation (%)"),
                                       (bottom, vmax[1], "units added")):
        axis = fig.add_axes([left + width + .115, bar_bottom, .012, .34])
        fig.colorbar(ScalarMappable(Normalize(0, bar_max), RAMP), cax=axis, label=label)
    fig.legend([Patch(color=GREEN), Patch(color=RED), Patch(facecolor="none", edgecolor=INK)],
               ["feasible as is", "needs a new site", "determined on"],
               loc="lower left", bbox_to_anchor=(.08, 0), ncol=3, frameon=False)
    fig.text(.99, .025, "stripes, left to right: remaining violation (exp1),\n"
             "repair at any node (exp2), repair at occupied nodes (exp3)",
             ha="right", va="center", fontsize=6)
    save(fig, "heatmap_merged")


# ---- the value of robust siting (Section 7) --------------------------------------------------
def value_figures(res):
    """Per investment, over ALL configurations: (a) the remaining violation, (b) the storage
    needed after a repair, (c) the share that is feasible or can be repaired."""
    x = np.arange(len(res.rows))
    robust = len(res.rows) - 1                       # the investment for w21-36

    def panel(height, ylabel):
        fig, ax = plt.subplots(figsize=(7.16, height))
        fig.subplots_adjust(left=.085, right=.75, top=.95, bottom=.55 / height)
        ax.set_xticks(x, [omega(r) for r in res.rows], rotation=90)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-.6, len(x) - .4)
        ax.axvline(res.n_single - .5, color=INK, lw=.8)
        ax.set_xlabel("storage investment determined on", fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_axisbelow(True)
        bare(ax, "left")
        return fig, ax

    def whiskers(ax, base, values, dx, colour, **marker):
        """From `base` to `base` + the worst configuration, with a marker at the mean."""
        possible = np.ma.masked_invalid(values)      # exp3: only what can be repaired
        worst, mean = base + possible.max(axis=1), base + possible.mean(axis=1)
        ax.vlines(x + dx, base, worst, color=colour, lw=.8)
        ax.hlines(worst, x + dx - .1, x + dx + .1, color=INK, lw=.7)
        ax.scatter(x + dx, mean, s=8, linewidths=.6, zorder=3, **marker)

    def legend(ax, handles, labels, title):
        ax.legend(handles, labels, title=title, loc="upper left", bbox_to_anchor=(1.01, 1),
                  frameon=False, borderaxespad=0, alignment="left", title_fontsize=7,
                  handlelength=1.2)

    def dot(**style):
        return Line2D([], [], ls="", markersize=3.5, **style)

    any_node = dict(marker="D", facecolors="white", edgecolors=ORANGE)
    occupied = dict(marker="D", facecolors=ORANGE, edgecolors=ORANGE)

    fig, ax = panel(1.4, "violation\n(%)")
    whiskers(ax, np.zeros(len(x)), res.violation, 0, BLUE, marker="o", color=BLUE)
    ax.set_ylim(0)
    ax.yaxis.grid(True, color=GRID, lw=.5)
    legend(ax, [Line2D([], [], color=BLUE, lw=.8), dot(marker="o", color=BLUE)],
           ["0 → worst", "mean"], "remaining violation in all\nconfigurations, without repair")
    save(fig, "value_a")

    fig, ax = panel(1.75, "storage\nunits")
    whiskers(ax, res.installed, res.added[2], -.14, MUTED, **any_node)
    whiskers(ax, res.installed, res.added[3], .14, INK, **occupied)
    ax.hlines(res.installed, x - .24, x + .24, color=INK, lw=.7)
    ax.axhline(res.installed[robust], color=MUTED, lw=.8, ls=":", zorder=0)
    ax.yaxis.grid(True, color=GRID, lw=.5)
    legend(ax, [Line2D([], [], color=INK, lw=.8),
                dot(marker="D", markerfacecolor="white", markeredgecolor=ORANGE),
                dot(marker="D", color=ORANGE), Line2D([], [], color=MUTED, lw=.8, ls=":")],
           ["installed → worst", "mean, any node", "mean, occupied nodes",
            f"installed for {omega(res.rows[robust])}"], "repair in all configurations")
    save(fig, "value_b")

    fig, ax = panel(1.5, "share (%)")
    for k, dx in ((2, -.2), (3, .2)):
        as_is = 100 * (res.added[k] == 0).mean(axis=1)
        new_site = 100 * np.isinf(res.added[k]).mean(axis=1)
        repairable = 100 - as_is - new_site
        ax.bar(x + dx, as_is, .34, color=GREEN)
        ax.bar(x + dx, repairable, .34, bottom=as_is, color=REPAIRED)
        ax.bar(x + dx, new_site, .34, bottom=as_is + repairable, color=RED)
    ax.set_ylim(0, 100)
    legend(ax, [Patch(color=GREEN), Patch(color=REPAIRED), Patch(color=RED)],
           ["feasible as is", "repairable", "needs a new site"],
           "repair at any node (left)\nor occupied nodes only (right)")
    save(fig, "value_c")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    results = Results()
    for number in (1, 2, 3):
        heatmap(results, number)
    merged_heatmap(results)
    value_figures(results)
