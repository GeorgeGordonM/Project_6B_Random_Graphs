"""Compare school labels on any-contact, >=100s, and >=600s graphs.

For Part 2 and Route A, use --shuffles 999 --repeats 5 --seed 42.
Part 2 uses the first 20s run. Route A compares the three thresholds.
The exploratory --split-by-gender and --both options permute joint labels
across the entire school. The report's within-class gender test is separate.
--self-test checks a tiny graph. Compare each graph only with its own baseline.
Requires numpy and matplotlib. Reads data/ and writes runs/thresholds/.

For fixed labels: L = product_{r<=s} p_rs^m_rs (1-p_rs)^(N_rs-m_rs).
N_rr = n_r(n_r-1)/2; N_rs = n_r*n_s for different groups.
The MLE is p_rs = m_rs/N_rs. S(g) is log(L) at these estimates.
This is the likelihood of the specific graph, so no binomial coefficient is used.
"""

import argparse
import csv
import math
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data"
OUTPUT = ROOT.parent / "runs" / "thresholds"
# Chosen before shuffling: 100s retains 881/2220 edges; 600s retains 267/2220.
# Neither is almost unchanged/empty (600s still connects 150 of 180 students).
CUTOFFS = (20, 100, 600)  # 20s is one recorded interval: the original graph.


def load_school(min_seconds=20):
    """Threshold total recorded pair time, retaining all metadata students."""
    if min_seconds <= 0:
        raise ValueError("Minimum contact seconds must be positive")
    with (ROOT / "highschool_2012_metadata.txt").open(encoding="utf-8-sig") as file:
        students = sorted(row for row in csv.reader(file, delimiter="\t") if row)
    ids, classes, genders = map(list, zip(*students))
    if len(set(ids)) != len(ids):
        raise ValueError("Student IDs must be unique")
    index = {student_id: i for i, student_id in enumerate(ids)}
    seconds = np.zeros((len(ids), len(ids)), dtype=int)
    seen = set()
    with (ROOT / "thiers_2012.csv").open(encoding="utf-8-sig") as file:
        for row in csv.reader(file, delimiter="\t"):
            if not row:
                continue
            timestamp, left, right, left_class, right_class = row
            i, j = index[left], index[right]
            if classes[i] != left_class or classes[j] != right_class:
                raise ValueError("Contact classes do not match the student metadata")
            interval = (int(timestamp), min(i, j), max(i, j))
            if i != j and interval not in seen:
                # Each unique pair/timestamp records 20s, not elapsed time
                # between first/last contacts; reversed duplicates count once.
                # https://sociopatterns.org/datasets/high-school-dynamic-contact-networks/
                seen.add(interval)
                seconds[i, j] += 20
                seconds[j, i] += 20
    return seconds >= min_seconds, classes, genders


def fit_sbm(adjacency, labels):
    """Return S(g), fitted probability matrix, and its group order."""
    groups = sorted(set(labels))
    members = [[i for i, label in enumerate(labels) if label == group] for group in groups]
    probabilities = np.full((len(groups), len(groups)), np.nan)
    terms = []
    for r in range(len(groups)):
        for s in range(r, len(groups)):
            nr, ns = len(members[r]), len(members[s])
            block = adjacency[np.ix_(members[r], members[s])]
            if r == s:
                possible = nr * (nr - 1) // 2
                edges = int(np.triu(block, k=1).sum())  # Count each edge once.
            else:
                possible = nr * ns
                edges = int(block.sum())
            if possible == 0:
                continue  # Singleton diagonal: probability unidentified (NaN).

            # Maximum likelihood estimate of the block edge probability.
            p_hat = edges / possible
            probabilities[r, s] = probabilities[s, r] = p_hat

            # Log-likelihood: edges*log(p) + nonedges*log(1-p).
            # Skip zero terms so empty/full blocks do not evaluate log(0).
            nonedges = possible - edges
            term = 0.0
            if edges:
                term += edges * math.log(p_hat)
            if nonedges:
                term += nonedges * math.log1p(-p_hat)
            terms.append(term)
    return math.fsum(terms), probabilities, groups


def compare(adjacency, labels, shuffles=999, seed=42):
    """Shuffle labels on the fixed graph; return fits, scores and block samples."""
    if shuffles < 1:
        raise ValueError("At least one shuffle is required")
    observed, probabilities, groups = fit_sbm(adjacency, labels)
    rng = random.Random(seed)
    scores = []
    shuffled_probabilities = []
    for _ in range(shuffles):
        shuffled_labels = list(labels)
        rng.shuffle(shuffled_labels)  # Each original label is used exactly once.
        score, shuffled_p, _ = fit_sbm(adjacency, shuffled_labels)
        scores.append(score)
        shuffled_probabilities.append(shuffled_p)

    # Monte Carlo p_hat; ties count, and the result is never zero.
    exceedances = sum(score >= observed for score in scores)
    p_value = (1 + exceedances) / (shuffles + 1)
    return (observed, probabilities, groups, scores, exceedances, p_value,
            np.asarray(shuffled_probabilities))


def plot_comparison(runs, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    observed, probabilities, groups = runs[0][:3]
    shuffled_mean = np.concatenate([run[6] for run in runs]).mean(axis=0)
    enrichment = np.divide(probabilities, shuffled_mean,
                           out=np.full_like(probabilities, np.nan), where=shuffled_mean > 0)
    names = [" / ".join(group) if isinstance(group, tuple) else group for group in groups]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    panels = [(probabilities, "Fitted block probabilities", 1),
              (shuffled_mean, "Mean shuffled probabilities (this graph)", 1),
              (enrichment, "Observed / shuffled mean (1 = baseline)",
               max(2, float(np.nanmax(enrichment))) if np.isfinite(enrichment).any() else 2)]
    for blocks, (matrix, heading, vmax) in zip(axes.flat, panels):
        image = blocks.imshow(np.ma.masked_invalid(matrix), cmap="Blues", vmin=0, vmax=vmax)
        blocks.set_xticks(range(len(groups)), names, rotation=60, ha="right")
        blocks.set_yticks(range(len(groups)), names)
        blocks.set_title(heading)
        for r in range(len(groups)):
            for s in range(len(groups)):
                p = matrix[r, s]
                blocks.text(s, r, "NA" if np.isnan(p) else f"{p:.3f}", ha="center", va="center",
                            fontsize=8, color="white" if p > .55 * vmax else "black")
        fig.colorbar(image, ax=blocks, shrink=.7)
    baseline = axes[1, 1]
    scores = np.concatenate([run[3] for run in runs])
    bins = np.histogram_bin_edges(scores, bins=30)
    for repeat, run in enumerate(runs, 1):
        baseline.hist(run[3], bins=bins, histtype="step", label=f"Run {repeat}: p={run[5]:.4g}")
    baseline.axvline(observed, color="firebrick", label=f"Observed: {observed:.2f}")
    baseline.set(title="Repeated shuffles of this graph only",
                 xlabel="Log-likelihood (do not compare across graphs)", ylabel="Number of shuffles")
    baseline.legend()
    if observed > max(scores) or observed < min(scores):
        zoom = baseline.inset_axes([.32, .43, .6, .42])
        for run in runs:
            zoom.hist(run[3], bins=bins, histtype="step")
        zoom.set_title("Repeated baselines (zoom)", fontsize=10)
        zoom.tick_params(labelsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def tiny_check():
    """A={1,2,3}, B={4,5}; edges 12,23,45,14. Check by hand."""
    adjacency = np.zeros((5, 5), dtype=bool)
    for i, j in [(0, 1), (1, 2), (3, 4), (0, 3)]:
        adjacency[i, j] = adjacency[j, i] = True
    labels = ["A", "A", "A", "B", "B"]
    # AA: 2/3 edges; AB: 1/6; BB: 1/1.
    score, probabilities, _ = fit_sbm(adjacency, labels)
    np.testing.assert_allclose(probabilities, [[2/3, 1/6], [1/6, 1]])
    expected = math.log((2/3)**2 * (1/3) * (1/6) * (5/6)**5)
    assert math.isclose(score, expected, abs_tol=1e-12)
    _, _, _, scores, count, p, shuffled_p = compare(adjacency, labels, shuffles=10, seed=20261008)
    assert count == 3 and p == 4/11  # Three tied shuffles, none above.
    assert shuffled_p.shape == (10, 2, 2)
    assert adjacency.sum() == 8 and labels == ["A", "A", "A", "B", "B"]
    print("Tiny example passed: sizes 3,2; edge counts 2,1,1; probabilities 2/3,1/6,1.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split-by-gender", action="store_true")
    mode.add_argument("--both", action="store_true")
    parser.add_argument("--shuffles", type=int, default=999)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        tiny_check()
        return
    if args.shuffles < 1 or args.repeats < 1:
        parser.error("--shuffles and --repeats must be positive")
    # Audit every graph before running any shuffles; never tune on test results.
    graphs = [(cutoff, *load_school(cutoff)) for cutoff in CUTOFFS]
    original_edges = int(graphs[0][1].sum()) // 2
    print("Fixed cutoffs selected using graph sizes only, before shuffle tests:")
    for cutoff, adjacency, _, _ in graphs:
        edges = int(adjacency.sum()) // 2
        retained = edges / original_edges if original_edges else 0
        isolates = int((~adjacency.any(axis=1)).sum())
        print(f"  >= {cutoff}s: {edges} edges ({retained:.1%} retained), {isolates} isolates")
    print("100s and 600s retained: neither almost unchanged nor almost empty in this dataset.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for split in ([False, True] if args.both else [args.split_by_gender]):
        for cutoff, adjacency, classes, genders in graphs:
            labels = list(zip(classes, genders)) if split else classes
            grouping = "class_gender" if split else "class"
            name = f"{grouping}_{cutoff}s"
            runs, block_rows, score_rows = [], [], []
            print(f"\n{name}: {args.repeats} independent batches of {args.shuffles} shuffles")
            for repeat in range(args.repeats):
                seed = args.seed + repeat
                run = compare(adjacency, labels, args.shuffles, seed)
                runs.append(run)
                observed, probabilities, groups, scores, count, p_value, shuffled_p = run
                print(f"  Seed {seed}: p_hat=(1+{count})/({args.shuffles}+1)={p_value:.6g}")
                summary.append([grouping, cutoff, int(adjacency.sum()) // 2, repeat + 1,
                                seed, args.shuffles, count, p_value])
                score_rows.extend([repeat + 1, seed, i, score]
                                  for i, score in enumerate([observed, *scores]))
                for r in range(len(groups)):
                    for s in range(r, len(groups)):
                        samples = shuffled_p[:, r, s]
                        mean = samples.mean()
                        low, high = np.quantile(samples, [.025, .975])
                        ratio = probabilities[r, s] / mean if mean > 0 else np.nan
                        block_rows.append([repeat + 1, seed, groups[r], groups[s],
                                           probabilities[r, s], mean, samples.std(), low, high, ratio])
            for suffix, header, rows in [
                ("probabilities", ["group", *groups],
                 ([group, *row] for group, row in zip(groups, probabilities))),
                ("block_baselines", ["repeat", "seed", "group1", "group2", "observed",
                                     "shuffled_mean", "shuffled_sd", "shuffled_q025",
                                     "shuffled_q975", "observed_over_shuffled_mean"], block_rows),
                ("scores", ["repeat", "seed", "shuffle (0=observed)", "score"], score_rows),
            ]:
                with (OUTPUT / f"{name}_{suffix}.csv").open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(header)
                    writer.writerows(rows)
            plot_comparison(runs, f"{grouping}: total recorded contact >= {cutoff}s",
                            OUTPUT / f"{name}_comparison.png")
    with (OUTPUT / "repeat_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["grouping", "min_seconds", "edges", "repeat", "seed",
                         "shuffles", "exceedances", "p_value"])
        writer.writerows(summary)
    print(f"\nResults: {OUTPUT}")
    print(f"Each batch has p-value resolution 1/{args.shuffles + 1}; identical floor values")
    print("do not mean zero Monte Carlo uncertainty. See repeated block means and histograms.")
    print("Block quantiles are pointwise shuffled reference ranges, not simultaneous tests.")
    print("Compare enrichment against each graph's own baseline, never raw scores across graphs.")
    print("Do the groups describe brief encounters and sustained contacts in the same way?")
    print("The any-contact graph includes sustained contacts too; cutoffs use cumulative time.")
    print("Small p indicates label-edge association, not necessarily more same-label contacts,")
    print("causation, or unique real communities.")
    if args.both:
        print("More groups can improve raw scores; compare each grouping to its own shuffled baseline.")


if __name__ == "__main__":
    main()
