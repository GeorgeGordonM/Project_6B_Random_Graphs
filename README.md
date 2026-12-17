# Are these really communities?

**Project 6B · Advanced Topics in Probability (WI4465)**

How well do recorded school classes explain face-to-face contacts? We compare the observed classes with shuffled labels on the 2012 SocioPatterns high-school network.

| Report section | Source code | Saved results |
| --- | --- | --- |
| [§2 · Part 1](#part-1-graph-construction) | [Build the contact graph](Code/analyze_contacts.py) | [Graph, Table 1 and Figures 1–2](results/part-1/) |
| [§3 · Part 2](#part-2-class-label-permutations) | [Fit the SBM and shuffle classes](Code/comparing_shuffled_labels.py#L62-L116) | [Scores and Figures 3–4](results/part-2/) |
| [§4 · Route A](#route-a-contact-duration) | [Test the three duration thresholds](Code/comparing_shuffled_labels.py#L200-L254) | [Class tests and Figures 5–7](results/route-a/) |
| [§4 · Gender within class](#gender-within-class) | Missing | Table 3 is in the report |
| [§5 · Route B](#route-b-daily-networks) | Missing | [Figures 8–9](results/route-b/) |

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
```

The last command covers both Part 2 and Route A. Each batch uses its own seed from 42 through 46. The script makes diagnostic plots. The original plotting scripts for the report's PNG figures are missing.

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

The repository lacks the original calculations for the within-class edge shares in Table 2, the MP\*2 exclusions, and the conditional and density-normalized connectivity measures in [Figures 5–7](results/route-a/).

### Gender within class

Table 3 keeps each student's class fixed and shuffles gender **within each class**. The code for the overall, within-class and between-class scores is missing. The exploratory `--split-by-gender` and `--both` options shuffle joint class and gender labels across the school. Their [saved outputs](unused/joint-labels/) answer a different question.

## Route B. Daily networks

[Figure 8](results/route-b/route_b_daily_edges_new.png) shows daily edges and active students. [Figure 9](results/route-b/route_b_relative_block_probabilities.png) compares block probabilities with each day's density. The code for the seven daily graphs, student participation, daily ratios and five batches of 999 shuffles per day is missing. Part 1 counts daily records only.
