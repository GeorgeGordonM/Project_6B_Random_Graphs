"""Shared analysis of the 2012 school data for Sections 4 and 5."""

import csv
from collections import defaultdict
from datetime import datetime
from itertools import combinations_with_replacement
from zoneinfo import ZoneInfo

import numpy as np

from comparing_shuffled_labels import ROOT as DATA

RUNS = DATA.parent / "runs"
CLASSES = ("MP*1", "MP*2", "PC", "PC*", "PSI*")


def load_contacts():
    """Return student metadata, cumulative seconds and daily simple graphs.

    Keep all students on each day, including those without a contact.
    Use the same lexicographic ID order as Part 2. Count a pair only once
    per 20-second interval, regardless of which student appears first.
    """
    with (DATA / "highschool_2012_metadata.txt").open(encoding="utf-8-sig") as file:
        students = sorted(row for row in csv.reader(file, delimiter="\t") if row)
    ids, labels, genders = map(np.array, zip(*students))
    index = {student: i for i, student in enumerate(ids)}
    if len(index) != len(ids) or set(genders) != {"F", "M"}:
        raise ValueError("Check student IDs and gender labels")
    classes = np.array([CLASSES.index(label) for label in labels])
    seconds = np.zeros((len(ids), len(ids)), dtype=int)
    days = defaultdict(lambda: np.zeros_like(seconds, dtype=bool))
    paris = ZoneInfo("Europe/Paris")
    seen = set()
    with (DATA / "thiers_2012.csv").open(encoding="utf-8-sig") as file:
        for row in csv.reader(file, delimiter="\t"):
            if not row:
                continue
            stamp, left, right, c1, c2 = row
            i, j = index[left], index[right]
            if (labels[i], labels[j]) != (c1, c2):
                raise ValueError("Class labels differ between contacts and metadata")
            key = int(stamp), min(i, j), max(i, j)
            if i == j or key in seen:
                continue
            seen.add(key)
            day = datetime.fromtimestamp(int(stamp), paris).date()
            days[day][i, j] = days[day][j, i] = True
            seconds[i, j] += 20
            seconds[j, i] += 20
    return ids, classes, genders, seconds, dict(sorted(days.items()))


def connectivity(graph, classes):
    """Fit class probabilities and compute the measures in Sections 4 and 5."""
    membership = np.eye(len(CLASSES), dtype=int)[classes]
    sizes = membership.sum(axis=0)
    # Each internal edge contributes two endpoints to the diagonal.
    endpoints = membership.T @ graph @ membership
    possible = np.outer(sizes, sizes) - np.diag(sizes)
    omega = endpoints / possible
    n = len(graph)
    density = endpoints.sum() / (n * (n - 1))
    internal = endpoints.diagonal()
    total = endpoints.sum(axis=1)
    return {
        "edges": int(endpoints.sum() // 2),
        "density": density,
        "share": internal.sum() / endpoints.sum(),
        "conditional": internal / total,
        "within": omega.diagonal() / density,
        "outside": (total - internal) / (sizes * (n - sizes)) / density,
        "relative": omega / density,
    }


def ratio_rows(key, matrix):
    for i, j in combinations_with_replacement(range(len(CLASSES)), 2):
        yield key, CLASSES[i], CLASSES[j], matrix[i, j]


def save_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
