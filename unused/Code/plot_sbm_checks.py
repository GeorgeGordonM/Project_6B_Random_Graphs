"""Show fitted probabilities and observed vs shuffled scores for both graphs.

Requires matplotlib. The statistical code itself uses only the standard library.
"""

from collections import Counter
from itertools import combinations
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Code.sbm_permutation_test import OUT, GRAPH, METADATA, fit_sbm, read_graph, read_genders, shuffle_fits, monte_carlo_p, write_csv
from Code.test_sbm_permutation import LABELS, EDGES


def probability_matrix(groups, fit):
    index = {g: i for i, g in enumerate(groups)}
    matrix = np.zeros((len(groups), len(groups)))
    for r, s, m, n, p, term in fit:
        matrix[index[r], index[s]] = matrix[index[s], index[r]] = p
    return matrix


def show_probabilities(ax, groups, sizes, fit, title):
    matrix = probability_matrix(groups, fit)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(groups)), groups, fontsize=10)
    ax.set_yticks(range(len(groups)), [f"{g} (n={sizes[g]})" for g in groups], fontsize=10)
    ax.tick_params(length=0, pad=8)
    for i in range(len(groups)):
        for j in range(len(groups)):
            ax.text(j, i, f"{100 * matrix[i, j]:.2f}%", ha="center", va="center",
                    fontsize=10 if len(groups) <= 2 else 8.5,
                    color="white" if matrix[i, j] > .55 else "#19242e")
    ax.set_title(title, loc="left", fontsize=12, pad=16, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)


def show_scores(ax, observed, scores, title):
    y = list(range(len(scores) + 1))
    ax.scatter(scores, y[1:], color="#426b8b", s=40, zorder=3)
    ax.scatter([observed], [0], color="#b54128", marker="D", s=62, zorder=4)
    ax.axvline(observed, color="#b54128", linestyle="--", linewidth=1, alpha=.6)
    lo, hi = min(scores + [observed]), max(scores + [observed])
    span = hi - lo
    ax.set_xlim(lo - .07 * span, hi + .20 * span)
    ax.set_ylim(len(scores) + .6, -.85)
    ax.set_yticks(y, ["Observed"] + [f"Shuffle {i}" for i in y[1:]], fontsize=9)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="x", color="#e4e7eb", linewidth=.8)
    ax.text(observed + .025 * span, 0, f"{observed:.2f}", va="center", color="#b54128", fontsize=9)
    ax.set_title(title, loc="left", fontsize=12, pad=16, fontweight="bold")
    ax.set_xlabel("Maximized log-likelihood (natural log; larger is better)", fontsize=10, labelpad=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#8995a1")


def main():
    tiny_score, tiny_fit = fit_sbm(LABELS, EDGES)
    tiny_runs = list(shuffle_fits(LABELS, EDGES, 10, 20261008))
    tiny_scores = [run[2] for run in tiny_runs]
    tiny_exceed, tiny_p = monte_carlo_p(tiny_score, tiny_scores)
    exact_rows = []
    for a in combinations(range(1, 6), 3):
        labels = tuple("A" if i in a else "B" for i in range(1, 6))
        score, fit = fit_sbm(labels, EDGES)
        exact_rows.append((" ".join(map(str, a)), *(row[2] for row in fit),
                           *(row[4] for row in fit), score, score >= tiny_score))
    tiny_result = {
        "vertices": [1, 2, 3, 4, 5], "edges": [[1, 2], [2, 3], [4, 5], [1, 4]],
        "observed_groups": {"A": [1, 2, 3], "B": [4, 5]},
        "observed_score": tiny_score,
        "observed_block_fits": [{"group1": r, "group2": s, "edges": m,
                                 "possible_edges": n, "p_hat": p} for r, s, m, n, p, term in tiny_fit],
        "shuffled_scores": tiny_scores, "B": 10, "seed": 20261008,
        "shuffled_above": sum(s > tiny_score for s in tiny_scores),
        "shuffled_tied": sum(s == tiny_score for s in tiny_scores),
        "shuffled_at_least_observed": tiny_exceed, "monte_carlo_p": tiny_p,
        "exact_allocation_count": len(exact_rows),
        "exact_above": sum(row[-2] > tiny_score for row in exact_rows),
        "exact_tied": sum(row[-2] == tiny_score for row in exact_rows),
        "exact_tail_probability": sum(row[-1] for row in exact_rows) / len(exact_rows),
    }
    (OUT / "tiny_sbm_check.json").write_text(json.dumps(tiny_result, indent=2) + "\n")
    write_csv(OUT / "tiny_sbm_exact_allocations.csv",
              ["A_vertices", "m_AA", "m_AB", "m_BB", "p_AA", "p_AB", "p_BB", "score", "at_least_observed"], exact_rows)
    write_csv(OUT / "tiny_sbm_shuffles.csv", ["shuffle", "A_vertices", "score", "at_least_observed"],
              [(i, " ".join(str(j+1) for j, g in enumerate(labels) if g == "A"), score, score >= tiny_score)
               for i, labels, score, fit in tiny_runs])

    vertices, school_labels, school_edges = read_graph(GRAPH)
    school_genders = read_genders(METADATA, vertices, school_labels)
    school_score, school_fit = fit_sbm(school_labels, school_edges)
    school_scores = [row[2] for row in shuffle_fits(school_labels, school_edges, 10, 20261008, school_genders)]
    saved = json.loads((OUT / "sbm_permutation_summary.json").read_text())
    assert math.isclose(school_score, saved["observed_score"], rel_tol=0, abs_tol=1e-12)
    assert school_scores == saved["shuffled_scores"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": True})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.7), gridspec_kw={"width_ratios": [1, 1.65]})
    fig.subplots_adjust(left=.11, right=.97, top=.88, bottom=.10, hspace=.57, wspace=.45)
    fig.suptitle("SBM probabilities and permutation checks", x=.05, y=.98, ha="left", fontsize=18, fontweight="bold")
    fig.text(.05, .935, "Fixed graphs; 10 shuffles; school class sizes and gender counts preserved; SBM refitted each time.",
             fontsize=11, color="#4b5563")
    show_probabilities(axes[0, 0], ["A", "B"], Counter(LABELS), tiny_fit, "Tiny graph: fitted probabilities")
    show_scores(axes[0, 1], tiny_score, tiny_scores, "Tiny graph: observed ties 3 shuffles (p = 4/11)")
    school_groups = sorted(set(school_labels))
    show_probabilities(axes[1, 0], school_groups, Counter(school_labels), school_fit, "School graph: fitted probabilities")
    show_scores(axes[1, 1], school_score, school_scores, f"School graph: {saved['shuffled_at_least_observed']} of 10 at least observed (p = {saved['monte_carlo_p']:.3f})")
    fig.text(.05, .022, "Each blue dot is one shuffle; the red diamond is the observed grouping. Both panels use the same seed: 20261008.",
             fontsize=10, color="#4b5563")
    fig.savefig(OUT / "sbm_validation.png", dpi=180, facecolor="white")
    fig.savefig(OUT / "sbm_validation.svg", facecolor="white")
    plt.close(fig)
    print(json.dumps(tiny_result, indent=2))
    print("School-graph scores match the gender-preserving permutations. Figure saved as sbm_validation.png and .svg.")


if __name__ == "__main__":
    main()
