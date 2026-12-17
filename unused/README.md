# Material outside the current report

The [main analysis guide](../README.md) links to the code and results used in the report.

| Folder | Contents |
| --- | --- |
| [report-draft](report-draft/) | Earlier GitHub draft from 8 December 2026. Compile `main.tex` from that directory to use the figures in [results](../results/). |
| [figures](figures/) | Eight earlier versions of the Route A and B plots. |
| [exploration](exploration/) | An unfinished notebook and a project chat link. |
| [joint-labels](joint-labels/) | School-wide shuffles of class and gender pairs. The [original mixed summary](joint-labels/duration_thresholds/repeat_summary.csv) retains both groupings. The [class-only summary](../results/route-a/repeat_summary.csv) contains its 15 class rows. |
| [threshold-diagnostics](threshold-diagnostics/) | Exploratory plots and empirical block baselines for the three contact thresholds. The report normalizes by graph density. |
| [Code](Code/) and [validation](validation/) | An earlier 10-shuffle test of student IDs within gender, its checks and saved output. This procedure differs from the class permutations in Part 2 and the within-class gender permutations in Route A. |

To check the earlier implementation, run these commands from this directory with the [project environment](../README.md#run-the-available-analyses) active. They write to `../runs/validation/`.

```sh
python -m unittest -v Code.test_sbm_permutation
python -m Code.sbm_permutation_test
python -m Code.plot_sbm_checks
```
