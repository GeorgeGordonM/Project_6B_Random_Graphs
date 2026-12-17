"""Route B. Fit daily networks, perform permutation tests and plot Figures 8–9."""

import argparse

import numpy as np

from comparing_shuffled_labels import compare
from route_analysis import CLASSES, RUNS, connectivity, load_contacts, ratio_rows, save_csv
from route_plots import plot_route_b


def daily_tests(graphs, classes, shuffles=999, repeats=5, seed=42):
    """Refit the class SBM after every shuffle. Keep all 180 vertices each day."""
    # Use the Part 2 class permutation routine and the same seeds across days.
    for day, graph in graphs.items():
        density = connectivity(graph, classes)["density"]
        for batch in range(repeats):
            observed, _, _, scores, count, p_value, blocks = compare(
                graph, classes.tolist(), shuffles, seed + batch)
            low, high = np.quantile(blocks / density, [.025, .975], axis=0)
            yield (day, batch + 1, seed + batch, observed, count, p_value,
                   scores, low, high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffles", type=int, default=999)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.shuffles < 1 or args.repeats < 1:
        parser.error("--shuffles and --repeats must be positive")

    ids, classes, _, seconds, graphs = load_contacts()
    out = RUNS / "route-b"
    out.mkdir(parents=True, exist_ok=True)
    daily = {day: connectivity(graph, classes) for day, graph in graphs.items()}
    active = np.array([a.any(axis=1) for a in graphs.values()])
    active_counts = active.sum(axis=1)
    totals = active.sum(axis=0)
    degree = (seconds > 0).sum(axis=1)
    save_csv(out / "daily_graphs.csv", ["day", "edges", "active", "isolates", "density"],
             ((day, stats["edges"], n, len(ids) - n, stats["density"])
              for (day, stats), n in zip(daily.items(), active_counts)))
    save_csv(out / "participation.csv", ["id", "active_days", "degree"],
             zip(ids, totals, degree))
    print("Isolated at least once:", (totals < len(graphs)).sum())
    print("Active on one day:", (totals == 1).sum(),
          "of whom degree at most five:", ((totals == 1) & (degree <= 5)).sum())

    ratios = {"all days": connectivity(seconds > 0, classes)["relative"]}
    ratios.update({day: stats["relative"] for day, stats in daily.items()})
    save_csv(out / "block_ratios.csv", ["day", "class1", "class2", "ratio"],
             (row for day, matrix in ratios.items() for row in ratio_rows(day, matrix)))

    summary, ranges, draws = [], [], []
    for day, batch, seed, observed, count, p, scores, low, high in daily_tests(
            graphs, classes, args.shuffles, args.repeats, args.seed):
        summary.append((day, batch, seed, args.shuffles, observed, count, p))
        draws.extend((day, batch, k, value) for k, value in enumerate([observed, *scores]))
        for i, j in zip(*np.triu_indices(len(CLASSES))):
            ranges.append((day, batch, CLASSES[i], CLASSES[j], ratios[day][i, j],
                           low[i, j], high[i, j]))
    save_csv(out / "daily_tests.csv",
             ["day", "batch", "seed", "shuffles", "observed", "exceedances", "p_value"], summary)
    save_csv(out / "daily_scores.csv", ["day", "batch", "shuffle_0_is_observed", "score"], draws)
    save_csv(out / "daily_ranges.csv",
             ["day", "batch", "class1", "class2", "observed_ratio", "q025", "q975"], ranges)
    plot_route_b(out, daily, active_counts, ratios)
    print("Saved Route B results to", out)


if __name__ == "__main__":
    main()
