"""Figures 5–9 for the duration and daily network analyses."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

from route_analysis import CLASSES

MARKERS = ("o", "s", "^", "D", "v")
NOTE = "Cell values: probability / graph density. Linear colors on either side of the baseline 1."


def finish(fig, path, **options):
    fig.savefig(path, **options)
    plt.close(fig)


def line_axes(ax, full, xmax, ylabel):
    ax.set_xticks(range(len(full)), [f"{t} s" for t in full])
    ax.set_xlim(-.12, xmax)
    ax.set_xlabel("Minimum cumulative contact time", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_linewidth(.8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e5e5", linewidth=.65)


def conditional(out, full, reduced):
    """Figure 5. Conditional probabilities with the MP*2 sensitivity analysis."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=600)
    fig.subplots_adjust(left=.12, right=.98, top=.97, bottom=.16)
    line_axes(ax, full, 2.32, "Within-class connection probability (%)")
    ax.set_ylim(60, 100)
    ax.set_yticks(range(60, 101, 10))
    # Separate the labels of the nearly coincident curves at 600 seconds.
    offsets = [-13, 0, 12, -2, 0]
    for i, label in enumerate(CLASSES):
        y = [100 * s["conditional"][i] for s in full.values()]
        ax.plot(y, color=f"C{i}", marker=MARKERS[i], linewidth=1.6,
                markersize=5, markeredgecolor="white", markeredgewidth=.5)
        ax.annotate(label, (2, y[-1]), xytext=(9, offsets[i]), textcoords="offset points",
                    va="center", color=f"C{i}")
    ax.plot(np.array(reduced) * 100, "--s", color="C1", linewidth=1.6,
            markersize=5, markerfacecolor="white", markeredgewidth=1,
            label="MP*2 excluding 629 and 649")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    finish(fig, out / "route_A_conditional_within_class_probability.png")


def combined(out, full):
    """Figure 6. Within-class and weighted outside-class rates relative to density."""
    fig, ax = plt.subplots(figsize=(8, 5.3), dpi=600)
    fig.subplots_adjust(left=.11, right=.98, top=.98, bottom=.14)
    line_axes(ax, full, 2.34, "Connection probability / graph density")
    ax.set_yscale("log", base=2)
    ax.set_ylim(.05, 20)
    ax.set_yticks(2. ** np.arange(-4, 4), ["1/16", "1/8", "1/4", "1/2", "1", "2", "4", "8"])
    ax.axhline(1, color="#333333", linewidth=1.2)
    ax.annotate("Graph-density baseline", (.02, 1), xytext=(0, 6), textcoords="offset points",
                color="#444444", fontsize=8.5)
    for i, label in enumerate(CLASSES):
        for key, style, adjust in (("within", "-", [0, 0, 0, -2, 0]),
                                   ("outside", "--", [-5, 5, 0, 0, 0])):
            y = [s[key][i] for s in full.values()]
            ax.plot(y, linestyle=style, color=f"C{i}", marker=MARKERS[i], linewidth=1.6,
                    markersize=4.8, markeredgecolor="white", markeredgewidth=.45)
            ax.annotate(label, (2, y[-1]), xytext=(8, adjust[i]), textcoords="offset points",
                        va="center", color=f"C{i}", fontsize=9)
    handles = [Line2D([], [], color="#333333", linestyle=style, linewidth=1.5, label=name)
               for style, name in (("-", "Within class"), ("--", "Outside class (weighted average)"))]
    ax.legend(handles=handles, loc="upper left", ncols=2, frameon=False, fontsize=9)
    finish(fig, out / "route_A_combined_within_outside_connectivity.png")


def matrix_panel(ax, matrix, title, norm, daily=False):
    edges = np.arange(len(CLASSES) + 1) - .5
    if daily:
        mesh = ax.pcolormesh(edges, edges, matrix, cmap="RdBu", norm=norm,
                             edgecolors="white", linewidth=2.88)
        ax.invert_yaxis()
    else:
        mesh = ax.imshow(matrix, interpolation="nearest", cmap="RdBu", norm=norm)
        ax.set_xticks(edges, minor=True)
        ax.set_yticks(edges, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
    fontsize = 9 if daily else 10
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right",
                  rotation_mode="default" if daily else "anchor")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.tick_params(which="both", length=0, labelsize=fontsize)
    ax.spines[:].set_visible(False)
    ax.set_title(title, fontsize=fontsize + 2)
    for (i, j), value in np.ndenumerate(matrix):
        dark = value < .46 or value > (5 if daily else 6)
        color = "white" if dark else ("black" if daily else "#222222")
        ax.text(j, i, f"{value:.2f}" if value else "0", va="center", ha="center",
                color=color, fontsize=8.5 if daily else fontsize)
    return mesh


def colorbar(fig, mesh, location, daily=False):
    bar = fig.colorbar(mesh, cax=fig.add_axes(location), ticks=[0, 1, 2, 4, 6, 8])
    bar.set_label("Block probability / graph density")
    if daily:
        bar.outline.set_visible(False)


def threshold_maps(out, full):
    """Figure 7. Use a single scale for all three thresholds."""
    fig = plt.figure(figsize=(12.8, 4.25), dpi=600)
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=9)
    # Centre three square panels with space on the right for the shared scale.
    side = .66 * 4.25 / 12.8
    for i, (t, stats) in enumerate(full.items()):
        centre = .4775 + (i - 1) * .3003902
        ax = fig.add_axes([centre - side / 2, .22, side, .66])
        mesh = matrix_panel(ax, stats["relative"], f"{t} s", norm)
    colorbar(fig, mesh, [.92, .26, .014, .58])
    fig.text(.48, .04, NOTE, color="#444444", ha="center", fontsize=9)
    finish(fig, out / "route_A_relative_block_probabilities_linear.png")


def weekday(day):
    return ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[day.weekday()]


def bars(out, daily, active_counts):
    """Figure 8. Heights count edges and labels count distinct active students."""
    fig, ax = plt.subplots(figsize=(3.6, 2.4), dpi=200)
    ink = "#52514e"
    x = np.arange(len(daily))
    edges = [s["edges"] for s in daily.values()]
    ax.bar(x, edges, width=.62, color="#2a78d6")
    ax.set_ylim(0, 1.25 * max(edges))
    ax.set_xticks(x, [f"{weekday(day)} {day.day}" for day in daily], rotation=45, ha="right")
    ax.set_ylabel("edges in the daily graph", fontsize=8, color=ink)
    ax.set_title("Edges per day", fontsize=8.5, color="#0b0b0b")
    ax.tick_params(colors=ink, labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#8a8984")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.7, color="#e8e7e4")
    for pos, count, n in zip(x, edges, active_counts):
        ax.text(pos, count + 1.75, str(n), va="bottom", ha="center", fontsize=6, color=ink)
    ax.text(.98, .98, "number above bar:\nactive students (of 180)", transform=ax.transAxes,
            va="top", ha="right", fontsize=6, color=ink)
    finish(fig, out / "route_b_daily_edges_new.png", bbox_inches="tight")


def daily_maps(out, ratios):
    """Figure 9. Place the pooled graph first, followed by the seven school days."""
    width, height = 1109, 581
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=8.43)
    side = 201.73
    for i, (day, matrix) in enumerate(ratios.items()):
        title = day if isinstance(day, str) else f"{weekday(day)} {day.day} Nov"
        row, col = divmod(i, 4)
        left = 48.861 + 248.927 * col
        bottom = 350.05 - 275 * row
        ax = fig.add_axes([left / width, bottom / height, side / width, side / height])
        mesh = matrix_panel(ax, matrix, title, norm, daily=True)
    colorbar(fig, mesh, [1044.795 / width, 157.46 / height, 15.595 / width, 311.88 / height],
             daily=True)
    fig.text(555.85 / width, 13 / height, NOTE, color="#444444", ha="center", fontsize=9.2)
    finish(fig, out / "route_b_relative_block_probabilities.png")


def plot_route_a(out, full, reduced):
    conditional(out, full, reduced)
    combined(out, full)
    threshold_maps(out, full)


def plot_route_b(out, daily, active_counts, ratios):
    bars(out, daily, active_counts)
    daily_maps(out, ratios)
