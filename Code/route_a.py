"""Route A. Compute Tables 2 and 3 and plot Figures 5–7."""

import argparse
import math

import numpy as np

from comparing_shuffled_labels import CUTOFFS
from route_analysis import CLASSES, RUNS, connectivity, load_contacts, ratio_rows, save_csv
from route_plots import plot_route_a

EXCLUDED = ("629", "649")
MP2 = CLASSES.index("MP*2")


def within_class_permutations(classes, genders, shuffles, seed):
    """Shuffle gender within each fixed class, starting afresh on every draw."""
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(classes == c) for c in np.unique(classes)]
    for _ in range(shuffles):
        shuffled = genders.copy()
        for pool in pools:
            values = genders[pool]
            rng.shuffle(values)
            shuffled[pool] = values
        yield shuffled


def gender_scores(graph, classes, assignments):
    """Maximise the ten-block Bernoulli likelihood for each assignment.

    The group sizes and numbers of possible pairs stay fixed. Only the
    observed edge counts change. Sum unordered block pairs once, separating
    the terms where the two blocks belong to the same recorded class.
    """
    u, v = np.where(np.triu(graph, 1))
    groups = 2 * len(CLASSES)
    i, j = np.triu_indices(groups)
    inside = i // 2 == j // 2
    sizes = np.bincount(2 * classes + (assignments[0] == "F"), minlength=groups)
    possible = np.where(i == j, sizes[i] * (sizes[i] - 1) // 2, sizes[i] * sizes[j])
    scores = []
    for gender in assignments:
        block = 2 * classes + (gender == "F")
        a, b = block[u], block[v]
        code = groups * np.minimum(a, b) + np.maximum(a, b)
        count = np.bincount(code, minlength=groups**2).reshape(groups, groups)[i, j]
        # At an empty or complete block the maximised contribution is zero.
        mixed = (count > 0) & (count < possible)
        terms = np.zeros(len(i))
        m, n = count[mixed], possible[mixed]
        p = m / n
        terms[mixed] = m * np.log(p) + (n - m) * np.log1p(-p)
        scores.append((math.fsum(terms), math.fsum(terms[inside]), math.fsum(terms[~inside])))
    return np.array(scores)


def gender_tests(graphs, classes, genders, shuffles=999, seed=42):
    """Use the same random assignments for all contact thresholds in Table 3."""
    assignments = [genders, *within_class_permutations(classes, genders, shuffles, seed)]
    for threshold, graph in graphs.items():
        scores = gender_scores(graph, classes, assignments)
        exceedances = (scores[1:] >= scores[0]).sum(axis=0)
        yield threshold, scores, (1 + exceedances) / (1 + shuffles)


def threshold_analysis(ids, classes, graphs):
    """Remove both MP*2 students and their incident edges before refitting."""
    excluded = np.isin(ids, EXCLUDED)
    if excluded.sum() != 2 or not (classes[excluded] == MP2).all():
        raise ValueError("Both excluded students must be in MP*2")
    keep = ~excluded
    full = {t: connectivity(graph, classes) for t, graph in graphs.items()}
    reduced = {t: connectivity(graph[np.ix_(keep, keep)], classes[keep])
               for t, graph in graphs.items()}
    return full, reduced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffles", type=int, default=999)
    args = parser.parse_args()
    if args.shuffles < 1:
        parser.error("--shuffles must be positive")

    ids, classes, genders, seconds, _ = load_contacts()
    graphs = {t: seconds >= t for t in CUTOFFS}
    full, reduced = threshold_analysis(ids, classes, graphs)
    out = RUNS / "route-a"
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "thresholds.csv", ["seconds", "edges", "density", "within_share"],
             ((t, s["edges"], s["density"], s["share"]) for t, s in full.items()))
    save_csv(out / "connectivity.csv",
             ["seconds", "class", "conditional", "relative_within", "relative_outside",
              "conditional_excluding_629_and_649"],
             ((t, name, s["conditional"][i], s["within"][i], s["outside"][i],
               reduced[t]["conditional"][i]) for t, s in full.items()
              for i, name in enumerate(CLASSES)))
    save_csv(out / "block_ratios.csv", ["seconds", "class1", "class2", "ratio"],
             (row for t, s in full.items() for row in ratio_rows(t, s["relative"])))

    table = []
    for t, scores, p in gender_tests(graphs, classes, genders, args.shuffles, args.seed):
        save_csv(out / f"gender_scores_{t}s.csv",
                 ["shuffle_0_is_observed", "overall", "within", "between"],
                 ((k, *row) for k, row in enumerate(scores)))
        table.append((t, args.seed, args.shuffles, *p))
        print(f"{t:3} s   gender p-values (overall, within, between):", *p)
    save_csv(out / "gender_tests.csv",
             ["seconds", "seed", "shuffles", "overall", "within", "between"], table)
    plot_route_a(out, full, [s["conditional"][MP2] for s in reduced.values()])
    print("Saved Route A results to", out)


if __name__ == "__main__":
    main()
