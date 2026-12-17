# Are these really communities?

**Project 6B · Advanced Topics in Probability (WI4465)**

How well do recorded school classes explain face-to-face contacts? We compare the observed classes with shuffled labels on the 2012 SocioPatterns high-school network.

| Report section | Source code | Saved results |
| --- | --- | --- |
| [§2 · Part 1](#part-1-graph-construction) | [Build the contact graph](Code/analyze_contacts.py) | [Graph, Table 1 and Figures 1–2](results/part-1/) |
| [§3 · Part 2](#part-2-class-label-permutations) | [Fit the SBM and shuffle classes](Code/comparing_shuffled_labels.py#L62-L116) | [Scores and Figures 3–4](results/part-2/) |
| [§4 · Route A](#route-a-contact-duration) | [Test the three duration thresholds](Code/comparing_shuffled_labels.py#L200-L254) | [Class tests](results/route-a/repeat_summary.csv) |
| [§4 · Connectivity and exclusions](#connectivity-and-exclusions) | [Calculate connectivity](Code/route_analysis.py#L54-L74) · [Exclude two MP\*2 students](Code/route_a.py#L67-L76) | Table 2 and [Figures 5–7](results/route-a/) |
| [§4 · Gender within class](#gender-within-class) | [Shuffle gender and calculate three scores](Code/route_a.py#L16-L64) | Table 3 in the report |
| [§5 · Route B](#route-b-daily-networks) | [Build and test the daily graphs](Code/route_b.py) | [Figures 8–9](results/route-b/) |

Overleaf holds the current report. The [project brief and papers](references/) accompany the analysis. The [unused folder](unused/) holds the earlier draft, alternative tests and superseded figures.

## Run the available analyses

Run these commands from the repository root with Python 3.9 or later. The scripts read the two [SocioPatterns input files](data/) and save new output under `runs/`, leaving the [saved results](results/) intact.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib tzdata
python Code/analyze_contacts.py
python Code/comparing_shuffled_labels.py --self-test
python Code/comparing_shuffled_labels.py --shuffles 999 --repeats 5 --seed 42
python Code/route_a.py
python Code/route_b.py
```

The class-label script covers Part 2 and the three thresholds in Route A. The two route scripts run independently using the [shared contact loader](Code/route_analysis.py#L17-L51) and [plotting functions](Code/route_plots.py). For the report layout, use Python 3.13, NumPy 2.5.5 and Matplotlib 3.11.2.

## Part 1. Graph construction

[`analyze_contacts.py`](Code/analyze_contacts.py#L64-L117) checks the contact records against the metadata and counts distinct 20-second intervals for each unordered pair. One or more intervals give an edge. The data contain 45,047 records, 180 students and 2,220 edges.

Compare `runs/part-1/` with the [graph summary](results/part-1/summary.json), [class densities](results/part-1/group_densities.csv) and [GraphML file](results/part-1/contact_graph.graphml). The original summary records checksums for CRLF line endings. Git stores the same input rows with LF line endings.

## Part 2. Class label permutations

[`fit_sbm`](Code/comparing_shuffled_labels.py#L62-L94) estimates the block probabilities and log-likelihood. [`compare`](Code/comparing_shuffled_labels.py#L97-L116) shuffles class labels on the fixed graph and refits the stochastic block model for each assignment. The [five-vertex self-test](Code/comparing_shuffled_labels.py#L166-L181) checks the fit and the treatment of ties.

Use **repeat 1, seed 42** in `runs/thresholds/class_20s_scores.csv`. Shuffle 0 of each batch is the observed score. None of the 999 shuffled scores reached it, giving *p* = 0.001.

[Saved scores](results/part-2/class_scores.csv) · [Test summary](results/part-2/class_summary.json) · [Fisher–Yates diagram source](results/part-2/fisher_yates_shuffle.tex) · [Figure 4](results/part-2/class_comparison.png)

## Route A. Contact duration

[`load_school`](Code/comparing_shuffled_labels.py#L31-L59) sums contact time for each pair and keeps all 180 students. The [threshold loop](Code/comparing_shuffled_labels.py#L200-L254) repeats the class-label test on each graph. Compare `runs/thresholds/repeat_summary.csv` with the [15 saved class tests](results/route-a/repeat_summary.csv).

| Minimum contact | Edges | Scores | Fitted probabilities |
| --- | ---: | --- | --- |
| 20 seconds | 2,220 | [20 s scores](results/route-a/class_20s_scores.csv) | [20 s matrix](results/route-a/class_20s_probabilities.csv) |
| 100 seconds | 881 | [100 s scores](results/route-a/class_100s_scores.csv) | [100 s matrix](results/route-a/class_100s_probabilities.csv) |
| 600 seconds | 267 | [600 s scores](results/route-a/class_600s_scores.csv) | [600 s matrix](results/route-a/class_600s_probabilities.csv) |

### Connectivity and exclusions

Run `python Code/route_a.py` for both Route A analyses. The [connectivity calculations](Code/route_analysis.py#L54-L74) give each threshold's edge count, density and share of within-class edges in `runs/route-a/thresholds.csv` (Table 2).

- [Figure 5](results/route-a/route_A_conditional_within_class_probability.png) shows the fraction of each class's edge endpoints that lead to classmates. The [MP\*2 calculation](Code/route_a.py#L67-L76) removes students 629 and 649 and all their incident edges before fitting the model again. The dashed line shows the resulting probabilities.
- [Figure 6](results/route-a/route_A_combined_within_outside_connectivity.png) divides the within-class and weighted outside-class probabilities by graph density. The values for Figures 5 and 6 are in `connectivity.csv`.
- [Figure 7](results/route-a/route_A_relative_block_probabilities_linear.png) shows each class pair's fitted probability divided by graph density. The values are in `block_ratios.csv`.

[Plot Figures 5 and 6](Code/route_plots.py#L33-L77) · [Plot Figure 7](Code/route_plots.py#L113-L125)

### Gender within class

For Table 3, [`route_a.py`](Code/route_a.py#L16-L64) shuffles gender **within each class** 999 times using seed 42. Each threshold uses the same assignments. The [ten-group model](Code/route_a.py#L29-L55) gives an overall score and separate scores for pairs in the same class and in different classes.

The nine *p*-values are in `runs/route-a/gender_tests.csv`. The three `gender_scores_*s.csv` files contain the observed score at shuffle 0 and the scores of all shuffled assignments. Ties count towards the *p*-value. The exploratory [joint-label analyses](unused/joint-labels/) shuffle class and gender together across the school.

## Route B. Daily networks

Run `python Code/route_b.py`. The [contact loader](Code/route_analysis.py#L17-L51) splits the observations by local date in Paris. Each graph retains all 180 students. The [daily permutation tests](Code/route_b.py#L12-L22) apply the Part 2 procedure separately to each day, using five batches of 999 shuffles with seeds 42 through 46.

The script writes its outputs to `runs/route-b/`.

| Output | Contents |
| --- | --- |
| `daily_graphs.csv` and `participation.csv` | Daily edges, active students, isolates, density, days of participation and all-days degree. [Figure 8](results/route-b/route_b_daily_edges_new.png) · [Plotting code](Code/route_plots.py#L132-L152) |
| `block_ratios.csv` | Fitted class-pair probabilities relative to the density of each graph, including the pooled graph. [Figure 9](results/route-b/route_b_relative_block_probabilities.png) · [Plotting code](Code/route_plots.py#L155-L171) |
| `daily_tests.csv` and `daily_scores.csv` | Observed scores, exceedances, *p*-values and individual shuffle scores for all 35 batches |
| `daily_ranges.csv` | Observed class-pair ratios and the 2.5th and 97.5th percentiles under shuffling |
